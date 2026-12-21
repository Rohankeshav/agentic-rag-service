"""Deterministic extractive baseline: return the retrieved sentence that
overlaps the question most, and cite the chunk that sentence came from.

This is a floor for answer scoring. It always cites a retrieved id, so it
isolates answer quality from citation-format failures.
"""

from __future__ import annotations

import re

from agentic_rag.generation.schema import AnswerDraft, RetrievedChunk
from agentic_rag.retrieval.search import tokenize

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def _sentences(text: str) -> list[str]:
    parts = [part.strip() for part in _SENTENCE_RE.split(text) if part.strip()]
    return parts or [text.strip()]


def _overlap(question_tokens: set[str], sentence: str) -> float:
    sent = set(tokenize(sentence))
    if not question_tokens or not sent:
        return 0.0
    return len(question_tokens & sent) / len(question_tokens)


class ExtractiveGenerator:
    name = "extractive-sentence"

    def generate(
        self, question: str, chunks: list[RetrievedChunk]
    ) -> tuple[AnswerDraft, str, int, int]:
        q_tokens = set(tokenize(question))
        best_sentence = ""
        best_id = ""
        best_score = -1.0
        for chunk in chunks:
            for sentence in _sentences(chunk.text):
                score = _overlap(q_tokens, sentence)
                if score > best_score:
                    best_score = score
                    best_sentence = sentence
                    best_id = chunk.chunk_id
        draft = AnswerDraft(
            answer=best_sentence,
            cited_chunk_ids=[best_id] if best_id else [],
            abstain=False,
        )
        return draft, draft.model_dump_json(), 0, 0
