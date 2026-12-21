"""FastAPI app with /health and /ask."""

from __future__ import annotations

import os
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from agentic_rag.generation.extractive import ExtractiveGenerator
from agentic_rag.generation.pipeline import AnswerPipeline
from agentic_rag.retrieval.build import load_retrievers
from agentic_rag.retrieval.embed import MiniLMEmbedder
from agentic_rag.serving.cache import CachingEmbedder, ResponseCache
from agentic_rag.serving.rate_limit import RateLimiter


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def _default_pipeline() -> AnswerPipeline | None:
    split = os.environ.get("RAG_SPLIT", "test")
    backend = os.environ.get("RAG_BACKEND", "extractive")
    try:
        dense, _bm25, _chunks = load_retrievers(split)  # type: ignore[arg-type]
    except FileNotFoundError:
        return None
    if backend == "flan":
        from agentic_rag.generation.local import FlanGenerator

        generator = FlanGenerator()
    elif backend == "claude":
        from agentic_rag.generation.claude import ClaudeGenerator

        generator = ClaudeGenerator()
    else:
        generator = ExtractiveGenerator()
    return AnswerPipeline(
        dense=dense,
        embedder=CachingEmbedder(MiniLMEmbedder()),
        generator=generator,
    )


def create_app(
    pipeline: AnswerPipeline | None = None,
    *,
    load_default: bool = True,
    rate_limiter: RateLimiter | None = None,
) -> FastAPI:
    app = FastAPI(title="agentic-rag")
    app.state.pipeline = (
        pipeline if pipeline is not None else (_default_pipeline() if load_default else None)
    )
    app.state.responses = ResponseCache()
    limit = int(os.environ.get("RAG_RATE_LIMIT", "30"))
    app.state.rate_limiter = rate_limiter or RateLimiter(max_requests=limit)

    @app.get("/health")
    def health() -> dict[str, Any]:
        ready = app.state.pipeline is not None
        return {"status": "ok" if ready else "missing_index", "ready": ready}

    @app.post("/ask")
    def ask(body: AskRequest, request: Request) -> dict[str, Any]:
        client = request.client.host if request.client else "unknown"
        if not app.state.rate_limiter.allow(client):
            raise HTTPException(status_code=429, detail="rate limit exceeded")
        pipeline = app.state.pipeline
        if pipeline is None:
            raise HTTPException(status_code=503, detail="index is not loaded")

        cached = app.state.responses.get(body.question)
        if cached is not None:
            payload = dict(cached)
            payload["cache_hit"] = True
            return payload

        started = time.perf_counter()
        result = pipeline.answer(body.question)
        total_ms = (time.perf_counter() - started) * 1000
        payload = {
            "question": result.question,
            "answer": result.answer,
            "cited_chunk_ids": result.cited_chunk_ids,
            "abstained": result.abstained,
            "citation_ok": result.citation_ok,
            "generator": result.generator,
            "cache_hit": False,
            "trace": {
                "total_ms": total_ms,
                "retrieved": len(result.retrieved),
            },
        }
        app.state.responses.put(body.question, payload)
        return payload

    return app


app = create_app()
