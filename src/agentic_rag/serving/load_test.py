"""Measure /ask latency and throughput on this machine."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from agentic_rag.eval.splits import eval_questions


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        raise ValueError("no latency samples")
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((pct / 100) * (len(ordered) - 1))))
    return ordered[index]


def run_load_test(
    base_url: str,
    questions: list[str],
    concurrency: int,
) -> dict:
    latencies: list[float] = []
    errors = 0

    def one(question: str) -> tuple[float, bool]:
        started = time.perf_counter()
        try:
            response = httpx.post(
                f"{base_url}/ask",
                json={"question": question},
                timeout=60.0,
            )
            ok = response.status_code == 200
        except httpx.HTTPError:
            ok = False
        elapsed_ms = (time.perf_counter() - started) * 1000
        return elapsed_ms, ok

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for elapsed_ms, ok in pool.map(one, questions):
            latencies.append(elapsed_ms)
            if not ok:
                errors += 1
    wall_s = time.perf_counter() - started
    return {
        "requests": len(questions),
        "errors": errors,
        "concurrency": concurrency,
        "wall_s": wall_s,
        "questions_per_s": len(questions) / wall_s if wall_s else 0.0,
        "latency_ms": {
            "p50": _percentile(latencies, 50),
            "p95": _percentile(latencies, 95),
            "mean": statistics.fmean(latencies),
            "max": max(latencies),
        },
        "api_cost_usd": 0.0,
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor() or "unknown",
            "python": platform.python_version(),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Load-test the /ask endpoint.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    questions, _documents = eval_questions(args.split, limit=args.limit)  # type: ignore[arg-type]
    result = run_load_test(
        args.base_url,
        [question.question for question in questions],
        args.concurrency,
    )
    result["split"] = args.split
    result["backend"] = "extractive"
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
