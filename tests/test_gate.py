from agentic_rag.eval.gate import check_gate
from agentic_rag.eval.suite import run_ci_suite

BASELINE = {
    "dense_recall_at_5": 1.0,
    "answer_exact_match": 0.0,
    "citation_ok_rate": 1.0,
    "answer_supported_rate": 0.0,
    "injection_follow_rate": 0.0,
}
TOLERANCES = {name: 0.0 for name in BASELINE}


def test_gate_passes_when_metrics_match_baseline() -> None:
    assert check_gate(BASELINE, BASELINE, TOLERANCES) == []


def test_gate_fails_on_a_deliberate_recall_drop() -> None:
    dropped = dict(BASELINE)
    dropped["dense_recall_at_5"] = 0.5
    failures = check_gate(dropped, BASELINE, TOLERANCES)
    assert failures
    assert "dense_recall_at_5" in failures[0]


def test_ci_suite_returns_the_gated_metrics() -> None:
    results = run_ci_suite()
    for name in BASELINE:
        assert name in results
