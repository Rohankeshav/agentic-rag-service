"""Text embedding.

Production uses `sentence-transformers/all-MiniLM-L6-v2` (384-d, local, no API
cost). Tests use `HashEmbedder`, a deterministic bag-of-tokens hash so CI does
not download model weights.
"""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

MINILM_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_DIM = 384
HASH_DIM = 64


class Embedder(Protocol):
    dim: int
    name: str

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an array of shape (len(texts), dim), L2-normalized."""


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return vectors / norms


class HashEmbedder:
    """Deterministic CPU embedder for tests. Not used for reported metrics."""

    dim = HASH_DIM
    name = "hash-embedder"

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in text.lower().split():
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:2], "little") % self.dim
                sign = 1.0 if digest[2] % 2 == 0 else -1.0
                out[i, idx] += sign
        return l2_normalize(out)


class MiniLMEmbedder:
    """Local MiniLM encoder. Downloads weights on first use (cached by HF)."""

    dim = MINILM_DIM
    name = MINILM_MODEL_NAME

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(MINILM_MODEL_NAME)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts,
            batch_size=64,
            show_progress_bar=len(texts) > 256,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(vectors, dtype=np.float32)
