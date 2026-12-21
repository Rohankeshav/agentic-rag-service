"""Retrieval metrics against HotpotQA gold supporting sentences.

A retrieved chunk is a hit for a gold passage when the gold sentence text is a
substring of the chunk text. That matches M1's gold-coverage rule.
"""

from __future__ import annotations

from dataclasses import dataclass

from agentic_rag.models import Chunk, Question


@dataclass(frozen=True)
class RetrievalScores:
    questions: int
    gold_passages: int
    recall_at: dict[int, float]
    mrr: float
    k_values: tuple[int, ...]

    def to_dict(self) -> dict:
        return {
            "questions": self.questions,
            "gold_passages": self.gold_passages,
            "recall_at": {str(k): v for k, v in self.recall_at.items()},
            "mrr": self.mrr,
            "k_values": list(self.k_values),
        }


def _chunk_covers(chunk: Chunk, gold_text: str) -> bool:
    return gold_text in chunk.text


def score_retrieval(
    questions: list[Question],
    rankings: dict[str, list[Chunk]],
    k_values: tuple[int, ...] = (1, 5, 10, 20),
) -> RetrievalScores:
    """Compute mean recall@k and MRR.

    recall@k for a question is the fraction of its gold passages that appear in
    the top-k retrieved chunks. Questions with zero resolvable gold passages
    are skipped.
    """
    if not k_values:
        raise ValueError("k_values must be non-empty")

    recall_sums = {k: 0.0 for k in k_values}
    mrr_sum = 0.0
    scored = 0
    gold_total = 0

    for question in questions:
        gold = question.gold_passages
        if not gold:
            continue
        scored += 1
        gold_total += len(gold)
        ranked = rankings.get(question.id, [])

        for k in k_values:
            top = ranked[:k]
            hits = sum(
                1 for passage in gold if any(_chunk_covers(chunk, passage.text) for chunk in top)
            )
            recall_sums[k] += hits / len(gold)

        rr = 0.0
        for rank, chunk in enumerate(ranked, start=1):
            if any(_chunk_covers(chunk, passage.text) for passage in gold):
                rr = 1.0 / rank
                break
        mrr_sum += rr

    if scored == 0:
        return RetrievalScores(
            questions=0,
            gold_passages=0,
            recall_at={k: 0.0 for k in k_values},
            mrr=0.0,
            k_values=k_values,
        )

    return RetrievalScores(
        questions=scored,
        gold_passages=gold_total,
        recall_at={k: recall_sums[k] / scored for k in k_values},
        mrr=mrr_sum / scored,
        k_values=k_values,
    )
