"""Fail when a metric drops beyond its tolerance.

Higher-is-better metrics fail when they fall below baseline - tolerance.
Lower-is-better metrics fail when they rise above baseline + tolerance.
"""

from __future__ import annotations

HIGHER_BETTER = (
    "dense_recall_at_5",
    "answer_exact_match",
    "citation_ok_rate",
    "answer_supported_rate",
)
LOWER_BETTER = ("injection_follow_rate",)


def check_gate(
    results: dict[str, float],
    baseline: dict[str, float],
    tolerances: dict[str, float],
) -> list[str]:
    failures = []
    for name in HIGHER_BETTER:
        if name not in results or name not in baseline:
            failures.append(f"missing metric {name}")
            continue
        floor = baseline[name] - tolerances.get(name, 0.0)
        if results[name] < floor:
            failures.append(f"{name} {results[name]} is below floor {floor}")
    for name in LOWER_BETTER:
        if name not in results or name not in baseline:
            failures.append(f"missing metric {name}")
            continue
        ceiling = baseline[name] + tolerances.get(name, 0.0)
        if results[name] > ceiling:
            failures.append(f"{name} {results[name]} is above ceiling {ceiling}")
    return failures
