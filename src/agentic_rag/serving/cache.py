"""In-memory caches for query embeddings and repeated /ask responses."""

from __future__ import annotations

import numpy as np

from agentic_rag.retrieval.embed import Embedder


class CachingEmbedder:
    """Cache one embedding vector per exact text."""

    def __init__(self, inner: Embedder) -> None:
        self.inner = inner
        self.dim = inner.dim
        self.name = inner.name
        self._cache: dict[str, np.ndarray] = {}
        self.hits = 0
        self.misses = 0

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = []
        missing = [text for text in texts if text not in self._cache]
        if missing:
            fresh = self.inner.embed(missing)
            for text, vector in zip(missing, fresh, strict=True):
                self._cache[text] = vector
            self.misses += len(missing)
        self.hits += len(texts) - len(missing)
        for text in texts:
            vectors.append(self._cache[text])
        return np.stack(vectors)


class ResponseCache:
    def __init__(self) -> None:
        self._items: dict[str, dict] = {}
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> dict | None:
        item = self._items.get(key)
        if item is None:
            self.misses += 1
            return None
        self.hits += 1
        return item

    def put(self, key: str, value: dict) -> None:
        self._items[key] = value
