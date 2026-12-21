"""Postgres + pgvector persistence for chunk embeddings."""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from agentic_rag.models import Chunk

DEFAULT_DATABASE_URL = "postgresql://rag:rag@localhost:5432/rag"


def database_url() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)


def connect(url: str | None = None) -> psycopg.Connection:
    conn = psycopg.connect(url or database_url())
    register_vector(conn)
    return conn


def init_schema(conn: psycopg.Connection, dim: int) -> None:
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY,
                doc_id TEXT NOT NULL,
                text TEXT NOT NULL,
                sentence_start INTEGER NOT NULL,
                sentence_end INTEGER NOT NULL,
                embedding vector({int(dim)}) NOT NULL,
                tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
            )
            """
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw "
            "ON chunks USING hnsw (embedding vector_cosine_ops)"
        )
        cur.execute("CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv)")
    conn.commit()


def replace_chunks(
    conn: psycopg.Connection,
    chunks: Sequence[Chunk],
    embeddings: np.ndarray,
) -> None:
    with conn.cursor() as cur:
        cur.execute("TRUNCATE chunks")
        rows = [
            (
                chunk.id,
                chunk.doc_id,
                chunk.text,
                chunk.sentence_start,
                chunk.sentence_end,
                embeddings[i],
            )
            for i, chunk in enumerate(chunks)
        ]
        cur.executemany(
            """
            INSERT INTO chunks (id, doc_id, text, sentence_start, sentence_end, embedding)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            rows,
        )
    conn.commit()


def dense_search(conn: psycopg.Connection, query_vec: np.ndarray, k: int) -> list[Chunk]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, doc_id, text, sentence_start, sentence_end
            FROM chunks
            ORDER BY embedding <=> %s
            LIMIT %s
            """,
            (query_vec, k),
        )
        return [
            Chunk(
                id=row[0],
                doc_id=row[1],
                text=row[2],
                sentence_start=row[3],
                sentence_end=row[4],
            )
            for row in cur.fetchall()
        ]


def keyword_search(conn: psycopg.Connection, query: str, k: int) -> list[Chunk]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, doc_id, text, sentence_start, sentence_end
            FROM chunks
            WHERE tsv @@ plainto_tsquery('english', %s)
            ORDER BY ts_rank_cd(tsv, plainto_tsquery('english', %s)) DESC
            LIMIT %s
            """,
            (query, query, k),
        )
        rows = cur.fetchall()
        if len(rows) < k:
            # Fall back to a broader ranking when the query shares few lexemes.
            cur.execute(
                """
                SELECT id, doc_id, text, sentence_start, sentence_end
                FROM chunks
                ORDER BY ts_rank_cd(tsv, plainto_tsquery('english', %s)) DESC
                LIMIT %s
                """,
                (query, k),
            )
            rows = cur.fetchall()
        return [
            Chunk(
                id=row[0],
                doc_id=row[1],
                text=row[2],
                sentence_start=row[3],
                sentence_end=row[4],
            )
            for row in rows
        ]
