"""The scoring against Sarol et al. (2024): no models, no data."""

from evals.citation_integrity import article, claim, three_way, two_way


def test_claim_is_the_citing_sentence_without_markers():
    row = {"citation_context": [{"text": "Earlier context."}, {"text": "ICS lowers ACE2 [<|multi_cit|>, <|other_cit|>] and IFN (<|other_cit|>)."}]}
    assert claim(row) == "ICS lowers ACE2 and IFN."


def test_article_splits_title_abstract_and_text():
    assert article("# T\n\n## Abstract\n\nA one.\n\n### Methods:\n\nA two.\n\n##\n\nBody.\n\n## References\n\nR.\n") == ("T", "A one. A two.", "A one. A two. Body.")
    assert article("T\n\n##\n\nA letter.\n") == ("T", "", "A letter.")  # no abstract


def test_scores_by_hand():
    pairs = [("ACCURATE", "ACCURATE"), ("ACCURATE", "IRRELEVANT"), ("NOT_ACCURATE", "ACCURATE"), ("IRRELEVANT", "IRRELEVANT")]
    s = three_way(pairs)
    assert s["micro_f1"] == 0.5 and s["f1"] == {"ACCURATE": 0.5, "NOT_ACCURATE": 0.0, "IRRELEVANT": 2 / 3}
    assert two_way(pairs) == {"accurate_passed": 0.5, "errors_flagged": 0.5, "flags_that_are_errors": 0.5, "balanced_accuracy": 0.5}
