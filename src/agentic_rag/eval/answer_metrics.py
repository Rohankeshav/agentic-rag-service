"""HotpotQA-style exact match and token F1 against gold answers.

Normalization follows the official HotpotQA evaluator: lowercase, strip
punctuation and articles, collapse whitespace. Yes/no answers only match
another yes/no, as in the SQuAD rule the Hotpot scorer inherited.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from dataclasses import dataclass

from agentic_rag.generation.schema import ABSTAIN_TEXT

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation)


def normalize_answer(text: str) -> str:
    lowered = text.lower()
    without_punc = "".join(ch for ch in lowered if ch not in _PUNCT)
    without_articles = _ARTICLES.sub(" ", without_punc)
    return " ".join(without_articles.split())


def exact_match(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def token_f1(prediction: str, gold: str) -> float:
    pred = normalize_answer(prediction)
    truth = normalize_answer(gold)
    if pred in {"yes", "no", "noanswer"} or truth in {"yes", "no", "noanswer"}:
        return float(pred == truth)
    pred_tokens = pred.split()
    gold_tokens = truth.split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision = same / len(pred_tokens)
    recall = same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def prediction_for_scoring(answer: str, abstained: bool) -> str:
    # Abstaining on an answerable HotpotQA question is scored as a miss.
    if abstained:
        return ""
    if normalize_answer(answer) == normalize_answer(ABSTAIN_TEXT):
        return ""
    return answer


@dataclass(frozen=True)
class AnswerScores:
    questions: int
    exact_match: float
    f1: float
    citation_ok_rate: float
    abstain_rate: float
    by_type: dict[str, dict[str, float]]

    def to_dict(self) -> dict:
        return {
            "questions": self.questions,
            "exact_match": self.exact_match,
            "f1": self.f1,
            "citation_ok_rate": self.citation_ok_rate,
            "abstain_rate": self.abstain_rate,
            "by_type": self.by_type,
        }


def score_answers(rows: list[dict]) -> AnswerScores:
    if not rows:
        raise ValueError("no answer rows to score")

    def mean(values: list[float]) -> float:
        return sum(values) / len(values)

    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["type"], []).append(row)

    def block(items: list[dict]) -> dict[str, float]:
        em = []
        f1 = []
        cite = []
        abstain = []
        for item in items:
            pred = prediction_for_scoring(item["answer"], item["abstained"])
            em.append(exact_match(pred, item["gold"]))
            f1.append(token_f1(pred, item["gold"]))
            cite.append(float(item["citation_ok"]))
            abstain.append(float(item["abstained"]))
        return {
            "questions": len(items),
            "exact_match": mean(em),
            "f1": mean(f1),
            "citation_ok_rate": mean(cite),
            "abstain_rate": mean(abstain),
        }

    overall = block(rows)
    return AnswerScores(
        questions=len(rows),
        exact_match=overall["exact_match"],
        f1=overall["f1"],
        citation_ok_rate=overall["citation_ok_rate"],
        abstain_rate=overall["abstain_rate"],
        by_type={name: block(items) for name, items in sorted(grouped.items())},
    )
