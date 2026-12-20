"""Compare single-shot RAG with the tool agent on the same eval split."""

from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path

from agentic_rag.agent.claude_agent import ClaudeAgent
from agentic_rag.agent.loop import MAX_STEPS, TIMEOUT_S, AgentLoop
from agentic_rag.agent.tools import CorpusTools
from agentic_rag.corpus.download import DEFAULT_DATA_DIR, HF_REVISION
from agentic_rag.eval.answer_metrics import score_answers
from agentic_rag.eval.splits import eval_questions
from agentic_rag.generation.cache import DEFAULT_CACHE_DIR, GenerationCache
from agentic_rag.generation.claude import ClaudeGenerator
from agentic_rag.generation.extractive import ExtractiveGenerator
from agentic_rag.generation.local import FLAN_MODEL_NAME, FlanGenerator
from agentic_rag.generation.pipeline import DEFAULT_TOP_K, AnswerPipeline
from agentic_rag.retrieval.build import DEFAULT_INDEX_DIR, load_retrievers
from agentic_rag.retrieval.embed import MINILM_MODEL_NAME, MiniLMEmbedder


def _generator(backend: str):
    if backend == "flan":
        return FlanGenerator()
    if backend == "extractive":
        return ExtractiveGenerator()
    if backend == "claude":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit("ANTHROPIC_API_KEY is not set. The key is never written to disk.")
        return ClaudeGenerator()
    raise ValueError(backend)


def _row(question, result) -> dict:
    return {
        "id": question.id,
        "type": question.type,
        "gold": question.answer,
        "answer": result.answer,
        "abstained": result.abstained,
        "abstain_reason": result.abstain_reason,
        "citation_ok": result.citation_ok,
    }


def run_agent_eval(
    split: str,
    backend: str,
    data_dir: Path = DEFAULT_DATA_DIR,
    index_dir: Path = DEFAULT_INDEX_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    limit: int | None = None,
) -> dict:
    questions, documents = eval_questions(split, data_dir, limit=limit)  # type: ignore[arg-type]
    dense, _bm25, chunks = load_retrievers(split, index_dir)  # type: ignore[arg-type]
    embedder = MiniLMEmbedder()
    generator = _generator(backend)
    cache = GenerationCache(cache_dir)
    single = AnswerPipeline(
        dense=dense,
        embedder=embedder,
        generator=generator,
        cache=cache,
        top_k=DEFAULT_TOP_K,
    )
    tools = CorpusTools(dense=dense, embedder=embedder, chunks=chunks, documents=documents)
    use_claude_tools = backend == "claude"
    agent = None if use_claude_tools else AgentLoop(tools=tools, generator=generator)
    claude_agent = ClaudeAgent(tools=tools) if use_claude_tools else None

    single_rows = []
    agent_rows = []
    step_counts = []
    timeouts = 0
    tool_errors = 0
    for i, question in enumerate(questions, start=1):
        single_result = single.answer(question.question)
        single_rows.append(_row(question, single_result))
        if claude_agent is not None:
            agent_result, trace = claude_agent.run(question.question)
        else:
            assert agent is not None
            agent_result, trace = agent.run(question.question)
        agent_rows.append(_row(question, agent_result))
        step_counts.append(len(trace))
        if agent_result.abstain_reason == "timeout":
            timeouts += 1
        tool_errors += sum(1 for item in trace if not item.ok)
        if i % 25 == 0 or i == len(questions):
            print(f"compared {i}/{len(questions)}", flush=True)

    single_scores = score_answers(single_rows)
    agent_scores = score_answers(agent_rows)
    return {
        "split": split,
        "backend": backend,
        "generator": FLAN_MODEL_NAME if backend == "flan" else backend,
        "dataset_revision": HF_REVISION,
        "embedding_model": MINILM_MODEL_NAME,
        "max_steps": MAX_STEPS,
        "timeout_s": TIMEOUT_S,
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor() or "unknown",
            "python": platform.python_version(),
        },
        "single_shot": single_scores.to_dict(),
        "agent": agent_scores.to_dict(),
        "agent_trace": {
            "mean_steps": sum(step_counts) / len(step_counts),
            "timeouts": timeouts,
            "tool_errors": tool_errors,
        },
        "limit": limit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare single-shot RAG with the agent.")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--backend", choices=["claude", "flan", "extractive"], default="flan")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run_agent_eval(
        args.split,
        args.backend,
        data_dir=args.data_dir,
        index_dir=args.index_dir,
        limit=args.limit,
    )
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
