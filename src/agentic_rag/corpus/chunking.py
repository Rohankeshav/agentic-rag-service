"""Sentence-aware chunking with stable chunk ids.

HotpotQA gold passages are individual sentences. Chunking packs whole sentences
into windows up to `max_chars` so a gold sentence is never split across chunks.
Chunk ids are deterministic given the same documents and parameters:
`{doc_id}::c{index:04d}`.
"""

from __future__ import annotations

from agentic_rag.models import Chunk, Document

DEFAULT_MAX_CHARS = 800


def chunk_document(document: Document, max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    """Pack `document.sentences` into chunks that stay under `max_chars` when possible.

    A single sentence longer than `max_chars` becomes its own chunk (never split),
    so every sentence belongs to exactly one chunk.
    """
    if max_chars < 1:
        raise ValueError(f"max_chars must be >= 1, got {max_chars}")

    chunks: list[Chunk] = []
    start = 0
    n = len(document.sentences)

    while start < n:
        end = start
        # Always take at least one sentence.
        text = document.sentences[start]
        end = start + 1
        while end < n:
            candidate = text + document.sentences[end]
            if len(candidate) > max_chars:
                break
            text = candidate
            end += 1

        chunk_index = len(chunks)
        chunks.append(
            Chunk(
                id=f"{document.id}::c{chunk_index:04d}",
                doc_id=document.id,
                text=text,
                sentence_start=start,
                sentence_end=end,
            )
        )
        start = end

    return chunks


def chunk_documents(
    documents: list[Document],
    max_chars: int = DEFAULT_MAX_CHARS,
) -> list[Chunk]:
    """Chunk every document; result order follows document order, then chunk index."""
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(chunk_document(document, max_chars=max_chars))
    return chunks
