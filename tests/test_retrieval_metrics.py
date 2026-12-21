from agentic_rag.eval.retrieval_metrics import score_retrieval
from agentic_rag.models import Chunk, GoldPassage, Question


def _q(qid: str, gold_texts: list[str]) -> Question:
    gold = tuple(
        GoldPassage(title="T", sent_id=i, doc_id="t", text=text)
        for i, text in enumerate(gold_texts)
    )
    return Question(
        id=qid,
        question="q",
        answer="a",
        type="bridge",
        level="easy",
        split="validation",
        gold_passages=gold,
    )


def _c(cid: str, text: str) -> Chunk:
    return Chunk(id=cid, doc_id="d", text=text, sentence_start=0, sentence_end=1)


def test_perfect_recall_and_mrr() -> None:
    questions = [_q("1", ["alpha", "beta"])]
    rankings = {"1": [_c("a", "alpha and more"), _c("b", "beta")]}
    scores = score_retrieval(questions, rankings, k_values=(1, 2))
    assert scores.recall_at[1] == 0.5
    assert scores.recall_at[2] == 1.0
    assert scores.mrr == 1.0


def test_mrr_uses_first_hit_rank() -> None:
    questions = [_q("1", ["gold"])]
    rankings = {"1": [_c("x", "nope"), _c("y", "contains gold here")]}
    scores = score_retrieval(questions, rankings, k_values=(2,))
    assert scores.mrr == 0.5
    assert scores.recall_at[2] == 1.0


def test_empty_ranking_is_zero() -> None:
    questions = [_q("1", ["gold"])]
    scores = score_retrieval(questions, {"1": []}, k_values=(5,))
    assert scores.recall_at[5] == 0.0
    assert scores.mrr == 0.0
