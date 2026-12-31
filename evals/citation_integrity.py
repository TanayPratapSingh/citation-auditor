"""Score the claim check on the test set of Sarol et al. (2024) and write a run report.

    python evals/citation_integrity.py annotations.zip

Data: Data/annotations.zip in github.com/ScienceNLP-Lab/Citation-Integrity (MIT). People
judged whether each citing sentence is accurate, given the full cited article.

Nothing is trained or tuned here. How labels map was fixed before the first run:
  two way    supported = accurate, anything else = an error
  three way  supported = ACCURATE, contradicted = NOT_ACCURATE, not_stated = IRRELEVANT
Their own three way merge is used for the truth (section 2.5.3 of the paper).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CLASSES = ("ACCURATE", "NOT_ACCURATE", "IRRELEVANT")
TRUTH = {"ACCURATE": "ACCURATE", "INDIRECT": "ACCURATE", "INDIRECT_NOT_REVIEW": "ACCURATE", "IRRELEVANT": "IRRELEVANT"}
GUESS = {"supported": "ACCURATE", "contradicted": "NOT_ACCURATE", "not_stated": "IRRELEVANT"}
TARGET = re.compile(r"<\|(multi_)?cit\|>")


def claim(row: dict) -> str:
    """The sentence that holds the target citation, without its citation markers."""
    text = next((c["text"] for c in row["citation_context"] if TARGET.search(c["text"])), row["citation_context"][0]["text"])
    text = re.sub(r"<\|\w+\|>", " ", text)
    text = re.sub(r"[(\[][\s,;.\-\u2013]*[)\]]", " ", text)
    return re.sub(r"\s+([.,;:])", r"\1", " ".join(text.split()))


def article(text: str) -> tuple[str, str, str]:
    """Title, abstract, and the whole text without headings or the reference list.

    The abstract is the first section with a name; a bare "##" is where a text without
    section names starts. A letter with no abstract gives an empty one, so only its title is used.
    """
    title, _, body = text.strip().partition("\n")
    body = re.split(r"^## References\s*$", body, flags=re.M)[0]
    first = re.search(r"^##(?!#)[ \t]*(.*)\n((?:(?!##(?!#)).*\n?)*)", body, re.M)
    prose = lambda t: " ".join(line for line in t.splitlines() if line.strip() and not line.startswith("#"))  # noqa: E731
    return title.lstrip("# "), prose(first[2]) if first and first[1].strip() else "", prose(body)


def three_way(pairs: list[tuple[str, str]]) -> dict:
    """pairs of (truth, guess). Micro F1 equals accuracy here, one label per citation."""
    f1 = {}
    for c in CLASSES:
        hit = sum(t == g == c for t, g in pairs)
        total = sum(t == c for t, _ in pairs) + sum(g == c for _, g in pairs)
        f1[c] = 2 * hit / total if total else 0.0
    return {"micro_f1": sum(t == g for t, g in pairs) / len(pairs), "macro_f1": sum(f1.values()) / 3, "f1": f1}


def two_way(pairs: list[tuple[str, str]]) -> dict:
    """How often the tool passes an accurate citation, and how often it flags an error."""
    good = [g == "ACCURATE" for t, g in pairs if t == "ACCURATE"]
    bad = [g != "ACCURATE" for t, g in pairs if t != "ACCURATE"]
    flagged = sum(bad) + len(good) - sum(good)
    return {
        "accurate_passed": sum(good) / len(good), "errors_flagged": sum(bad) / len(bad),
        "flags_that_are_errors": sum(bad) / flagged if flagged else 0.0,
        "balanced_accuracy": (sum(good) / len(good) + sum(bad) / len(bad)) / 2,
    }


def score(rows: list[dict]) -> dict:
    pairs = lambda rs: [(r["truth"], r["guess"]) for r in rs]  # noqa: E731
    out = {"three_way": three_way(pairs(rows)), "two_way": two_way(pairs(rows))}
    papers: dict[str, list] = {}
    for r in rows:
        papers.setdefault(r["cited"], []).append(r)
    rng, draws = random.Random(20261231), []
    for _ in range(2000):  # whole cited articles are redrawn, since their citations are alike
        ps = pairs([r for k in rng.choices(list(papers), k=len(papers)) for r in papers[k]])
        draws.append((three_way(ps)["macro_f1"], two_way(ps)["balanced_accuracy"]))
    for name, i in (("macro_f1_ci95", 0), ("balanced_accuracy_ci95", 1)):
        v = sorted(d[i] for d in draws)
        out[name] = [v[49], v[1949]]
    out["passed_by_their_label"] = {
        k: {"passed": sum(r["guess"] == "ACCURATE" for r in rows if r["label"] == k), "of": n}
        for k, n in Counter(r["label"] for r in rows).most_common()
    }
    out["by_group"] = {k: {"citations": len(g), **two_way(pairs(g))} for k in ("alone", "grouped") if (g := [r for r in rows if r["cited_in"] == k])}
    return out


def main() -> None:
    from auditor.support import Support

    path = Path(sys.argv[1])
    z = zipfile.ZipFile(path)
    names = [n for n in z.namelist() if n.startswith("annotations/Test/")]
    papers = {Path(n).stem: article(z.read(n).decode()) for n in names if "/references/" in n and n.endswith(".txt")}
    tests = [(n.split("/")[3], Path(n).stem, json.loads(z.read(n))) for n in names if "/citations/" in n and n.endswith(".json")]
    support, order = Support(), sorted(papers)
    out = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"), "data": "Sarol et al. 2024, test set, doi 10.1093/bioinformatics/btae420",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "citations": len(tests), "cited_articles": len(papers), "models": support.models,
        "truth": Counter(TRUTH.get(d["label"], "NOT_ACCURATE") for *_, d in tests),
        "always_accurate": three_way([(TRUTH.get(d["label"], "NOT_ACCURATE"), "ACCURATE") for *_, d in tests]),
        "their_published_three_way": {"MultiVerS, title and abstract": [0.56, 0.43], "MultiVerS, top 20 sentences": [0.59, 0.52], "GPT-4": [0.65, 0.45], "order": ["micro_f1", "macro_f1"]},
        "evidence": {},
    }
    for name, part in (("title_and_abstract", 1), ("full_text", 2)):
        support.index({i: (papers[k][0], papers[k][part]) for i, k in enumerate(order)})
        rows = []
        for cited, cid, d in tests:
            got = support._one(claim(d), order.index(cited))["label"]
            rows.append({"cited": cited, "id": cid, "label": d["label"], "truth": TRUTH.get(d["label"], "NOT_ACCURATE"), "tool": got, "guess": GUESS[got],
                         "cited_in": "grouped" if "<|multi_cit|>" in d["citing_paragraph"] else "alone"})
        out["evidence"][name] = {**score(rows), "rows": rows}
        print(name, json.dumps({k: v for k, v in out["evidence"][name].items() if k != "rows"}), flush=True)
    dest = ROOT / f"runs/{datetime.now(UTC):%Y%m%dT%H%M%SZ}-citation-integrity.json"
    dest.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", dest.relative_to(ROOT))


if __name__ == "__main__":
    main()
