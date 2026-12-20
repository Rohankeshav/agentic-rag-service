"""Score cited answers on a fixed eval split."""

from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path

from agentic_rag.corpus.download import DEFAULT_DATA_DIR, HF_REVISION
from agentic_rag.eval.answer_metrics import score_answers
from agentic_rag.eval.splits import eval_questions
from agentic_rag.generation.cache import DEFAULT_CACHE_DIR, GenerationCache
from agentic_rag.generation.claude import DEFAULT_MODEL, ClaudeGenerator
from agentic_rag.generation.extractive import ExtractiveGenerator
from agentic_rag.generation.local import FLAN_MODEL_NAME, FlanGenerator
from agentic_rag.generation.pipeline import DEFAULT_TOP_K, MIN_DENSE_SCORE, AnswerPipeline
from agentic_rag.retrieval.build import DEFAULT_INDEX_DIR, load_retrievers
from agentic_rag.retrieval.embed import MINILM_MODEL_NAME, MiniLMEmbedder


def build_generator(backend: str):
    if backend == "claude":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit(
                "ANTHROPIC_API_KEY is not set. Use --backend flan or --backend extractive, "
                "or export a key. The key is never written to disk."
            )
        return ClaudeGenerator()
    if backend == "flan":
        return FlanGenerator()
    if backend == "extractive":
        return ExtractiveGenerator()
    raise ValueError(f"unknown backend: {backend}")


def run_answer_eval(
    split: str,
    backend: str,
    data_dir: Path = DEFAULT_DATA_DIR,
    index_dir: Path = DEFAULT_INDEX_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    limit: int | None = None,
    top_k: int = DEFAULT_TOP_K,
) -> dict:
    questions, _documents = eval_questions(split, data_dir, limit=limit)  # type: ignore[arg-type]
    dense, _bm25, _chunks = load_retrievers(split, index_dir)  # type: ignore[arg-type]
    generator = build_generator(backend)
    pipeline = AnswerPipeline(
        dense=dense,
        embedder=MiniLMEmbedder(),
        generator=generator,
        cache=GenerationCache(cache_dir),
        top_k=top_k,
    )

    rows = []
    api_calls = 0
    cache_hits = 0
    input_tokens = 0
    output_tokens = 0
    for i, question in enumerate(questions, start=1):
        result = pipeline.answer(question.question)
        retrieval_abstain = result.abstain_reason in {
            "no_hits",
            "low_score",
            "no_lexical_overlap",
        }
        if result.cache_hit:
            cache_hits += 1
        elif not retrieval_abstain:
            # One generate() per question. Flan issues two local forwards inside it.
            api_calls += 1
        input_tokens += result.input_tokens
        output_tokens += result.output_tokens
        rows.append(
            {
                "id": question.id,
                "type": question.type,
                "gold": question.answer,
                "answer": result.answer,
                "abstained": result.abstained,
                "abstain_reason": result.abstain_reason,
                "citation_ok": result.citation_ok,
                "cited_chunk_ids": result.cited_chunk_ids,
                "invalid_cited_chunk_ids": result.invalid_cited_chunk_ids,
            }
        )
        if i % 50 == 0 or i == len(questions):
            print(f"answered {i}/{len(questions)}", flush=True)

    scores = score_answers(rows)
    reasons: dict[str, int] = {}
    for row in rows:
        if row["abstained"]:
            reasons[row["abstain_reason"] or "unknown"] = (
                reasons.get(row["abstain_reason"] or "unknown", 0) + 1
            )
    model_name = {
        "claude": DEFAULT_MODEL,
        "flan": FLAN_MODEL_NAME,
        "extractive": ExtractiveGenerator.name,
    }[backend]
    return {
        "split": split,
        "backend": backend,
        "generator": model_name,
        "dataset_revision": HF_REVISION,
        "embedding_model": MINILM_MODEL_NAME,
        "retriever": "dense",
        "top_k": top_k,
        "min_dense_score": MIN_DENSE_SCORE,
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor() or "unknown",
            "python": platform.python_version(),
        },
        "scores": scores.to_dict(),
        "abstain_reasons": reasons,
        "generator_calls": api_calls,
        "cache_hits": cache_hits,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "limit": limit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate cited answers against gold.")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--backend", choices=["claude", "flan", "extractive"], default="flan")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run_answer_eval(
        args.split,
        args.backend,
        data_dir=args.data_dir,
        index_dir=args.index_dir,
        cache_dir=args.cache_dir,
        limit=args.limit,
        top_k=args.top_k,
    )
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
