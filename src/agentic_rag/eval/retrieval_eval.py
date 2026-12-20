"""Score dense and BM25 retrieval on a fixed eval split."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

from agentic_rag.corpus.download import DEFAULT_DATA_DIR, HF_REVISION
from agentic_rag.eval.retrieval_metrics import score_retrieval
from agentic_rag.eval.splits import eval_questions
from agentic_rag.retrieval.build import DEFAULT_INDEX_DIR, load_retrievers
from agentic_rag.retrieval.embed import MINILM_MODEL_NAME, MiniLMEmbedder


def run_retrieval_eval(
    split: str,
    data_dir: Path = DEFAULT_DATA_DIR,
    index_dir: Path = DEFAULT_INDEX_DIR,
    k_values: tuple[int, ...] = (1, 5, 10, 20),
    limit: int | None = None,
) -> dict:
    questions, _documents = eval_questions(split, data_dir, limit=limit)  # type: ignore[arg-type]
    dense, bm25, _chunks = load_retrievers(split, index_dir)  # type: ignore[arg-type]
    embedder = MiniLMEmbedder()
    max_k = max(k_values)

    dense_rankings: dict[str, list] = {}
    bm25_rankings: dict[str, list] = {}
    query_vecs = embedder.embed([q.question for q in questions])
    dense_hits = dense.search_many(query_vecs, max_k)
    for question, hits in zip(questions, dense_hits, strict=True):
        dense_rankings[question.id] = [chunk for chunk, _score in hits]
        bm25_rankings[question.id] = [
            chunk for chunk, _score in bm25.search(question.question, max_k)
        ]

    dense_scores = score_retrieval(questions, dense_rankings, k_values)
    bm25_scores = score_retrieval(questions, bm25_rankings, k_values)
    return {
        "split": split,
        "dataset_revision": HF_REVISION,
        "embedding_model": MINILM_MODEL_NAME,
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor() or "unknown",
            "python": platform.python_version(),
        },
        "dense": dense_scores.to_dict(),
        "bm25": bm25_scores.to_dict(),
        "limit": limit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate dense and BM25 retrieval.")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run_retrieval_eval(
        args.split, data_dir=args.data_dir, index_dir=args.index_dir, limit=args.limit
    )
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
