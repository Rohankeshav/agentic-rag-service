import numpy as np
from fastapi.testclient import TestClient

from agentic_rag.generation.extractive import ExtractiveGenerator
from agentic_rag.generation.pipeline import AnswerPipeline
from agentic_rag.models import Chunk
from agentic_rag.retrieval.search import DenseIndex
from agentic_rag.serving.app import create_app
from agentic_rag.serving.rate_limit import RateLimiter


class FixedEmbedder:
    dim = 2
    name = "fixed"

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)


def _client(max_requests: int = 30) -> TestClient:
    chunks = [
        Chunk(
            id="oz::c0000",
            doc_id="oz",
            text="Return to Oz is loosely based on The Marvelous Land of Oz.",
            sentence_start=0,
            sentence_end=1,
        )
    ]
    pipeline = AnswerPipeline(
        dense=DenseIndex(chunks, np.array([[1.0, 0.0]], dtype=np.float32)),
        embedder=FixedEmbedder(),
        generator=ExtractiveGenerator(),
        min_dense_score=0.5,
    )
    app = create_app(
        pipeline,
        load_default=False,
        rate_limiter=RateLimiter(max_requests=max_requests, window_s=60),
    )
    return TestClient(app)


def test_health_and_ask_return_a_cited_answer() -> None:
    client = _client()
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["ready"] is True
    first = client.post("/ask", json={"question": "Which book is Return to Oz based on?"})
    assert first.status_code == 200
    body = first.json()
    assert body["cited_chunk_ids"] == ["oz::c0000"]
    assert body["trace"]["total_ms"] >= 0
    assert body["cache_hit"] is False
    second = client.post("/ask", json={"question": "Which book is Return to Oz based on?"})
    assert second.json()["cache_hit"] is True


def test_rate_limit_returns_429() -> None:
    client = _client(max_requests=1)
    assert (
        client.post("/ask", json={"question": "Which book is Return to Oz based on?"}).status_code
        == 200
    )
    blocked = client.post("/ask", json={"question": "A different question about Oz?"})
    assert blocked.status_code == 429
