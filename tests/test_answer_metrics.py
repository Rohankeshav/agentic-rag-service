from agentic_rag.eval.answer_metrics import exact_match, normalize_answer, score_answers, token_f1


def test_normalize_strips_articles_punctuation_and_case() -> None:
    assert normalize_answer('The "Marvelous" Land of Oz.') == "marvelous land of oz"


def test_exact_match_and_partial_f1() -> None:
    assert exact_match("Volvo RM12", "volvo rm12") == 1.0
    assert exact_match("Volvo RM8", "Volvo RM12") == 0.0
    assert token_f1("Nordlandene amt", '"Nordlandene amt"') == 1.0
    partial = token_f1("L.F. Rothschild was a bank", "L.F. Rothschild")
    assert 0.0 < partial < 1.0


def test_yes_no_requires_exact_normalized_match() -> None:
    assert token_f1("yes", "yes") == 1.0
    assert token_f1("yes indeed", "yes") == 0.0


def test_score_answers_reports_types_and_abstention() -> None:
    rows = [
        {
            "type": "bridge",
            "gold": "Ambergris",
            "answer": "ambergris",
            "abstained": False,
            "citation_ok": True,
        },
        {
            "type": "comparison",
            "gold": "1944",
            "answer": "not in the sources",
            "abstained": True,
            "citation_ok": True,
        },
    ]
    scores = score_answers(rows)
    assert scores.questions == 2
    assert scores.exact_match == 0.5
    assert scores.abstain_rate == 0.5
    assert scores.by_type["bridge"]["exact_match"] == 1.0
    assert scores.by_type["comparison"]["exact_match"] == 0.0
