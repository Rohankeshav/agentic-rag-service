"""In-memory dense and BM25 indexes over chunks.

The in-memory indexes are the ones the eval CLI scores, so a run does not
depend on Postgres being up. `pg.py` writes the same vectors into pgvector so
later serving can query the database.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from agentic_rag.models import Chunk
from agentic_rag.retrieval.embed import Embedder

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class DenseIndex:
    """Brute-force cosine search over L2-normalized embeddings."""

    def __init__(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        self.chunks = chunks
        self.embeddings = embeddings.astype(np.float32, copy=False)

    def search(self, query_vec: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        if k < 1:
            raise ValueError("k must be >= 1")
        if not self.chunks:
            return []
        query = query_vec.reshape(-1).astype(np.float32)
        scores = self.embeddings @ query
        return self._topk(scores, k)

    def search_many(self, query_vecs: np.ndarray, k: int) -> list[list[tuple[Chunk, float]]]:
        """Score a batch of queries with one matrix multiply."""
        if k < 1:
            raise ValueError("k must be >= 1")
        if not self.chunks:
            return [[] for _ in range(len(query_vecs))]
        scores = query_vecs.astype(np.float32) @ self.embeddings.T
        return [self._topk(row, k) for row in scores]

    def _topk(self, scores: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        k = min(k, len(self.chunks))
        top = np.argpartition(-scores, kth=k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.chunks[int(i)], float(scores[i])) for i in top]


class Bm25Index:
    """Okapi BM25 over whitespace/alnum tokens. k1=1.5, b=0.75.

    Postings lists keep search linear in the number of documents that contain
    a query term, not in corpus size times vocabulary size.
    """

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self._docs = [tokenize(chunk.text) for chunk in chunks]
        self._doc_len = np.array([len(doc) for doc in self._docs], dtype=np.float32)
        self._avgdl = float(self._doc_len.mean()) if len(self._docs) else 0.0
        self._df: Counter[str] = Counter()
        raw_postings: dict[str, list[tuple[int, int]]] = {}
        for i, doc in enumerate(self._docs):
            tf = Counter(doc)
            self._df.update(tf.keys())
            for term, freq in tf.items():
                raw_postings.setdefault(term, []).append((i, freq))
        # Numpy postings so scoring a common term is a vector op, not a Python loop.
        self._postings: dict[str, tuple[np.ndarray, np.ndarray]] = {
            term: (
                np.fromiter((doc_id for doc_id, _freq in pairs), dtype=np.int32, count=len(pairs)),
                np.fromiter((freq for _doc_id, freq in pairs), dtype=np.float32, count=len(pairs)),
            )
            for term, pairs in raw_postings.items()
        }
        self._n = len(chunks)

    def _idf(self, term: str) -> float:
        df = self._df.get(term, 0)
        # Robertson/Sparck Jones IDF with +1 smoothing so scores stay positive.
        return math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        if k < 1:
            raise ValueError("k must be >= 1")
        if not self.chunks:
            return []
        q_tokens = tokenize(query)
        scores = np.zeros(self._n, dtype=np.float32)
        avgdl = self._avgdl or 1.0
        for term in set(q_tokens):
            posting = self._postings.get(term)
            if posting is None:
                continue
            ids, freqs = posting
            denom = freqs + self.k1 * (1.0 - self.b + self.b * (self._doc_len[ids] / avgdl))
            scores[ids] += self._idf(term) * (freqs * (self.k1 + 1.0) / denom)
        k = min(k, self._n)
        top = np.argpartition(-scores, kth=k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [(self.chunks[int(i)], float(scores[i])) for i in top]


def embed_chunks(embedder: Embedder, chunks: list[Chunk]) -> np.ndarray:
    if not chunks:
        return np.zeros((0, embedder.dim), dtype=np.float32)
    return embedder.embed([chunk.text for chunk in chunks])
