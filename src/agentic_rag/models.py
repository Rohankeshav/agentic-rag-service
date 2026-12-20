"""Shared typed records for documents, chunks, and labelled questions.

These models are the contract between the corpus loader (M1), the retriever (M2),
and later answer / agent stages. Keeping them in one place means every stage
reads and writes the same shapes.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class Document(BaseModel):
    """One Wikipedia paragraph from HotpotQA, keyed by article title."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    title: str
    sentences: tuple[str, ...]
    text: str
    source_split: str

    @classmethod
    def from_sentences(
        cls,
        *,
        doc_id: str,
        title: str,
        sentences: list[str],
        source_split: str,
    ) -> Document:
        # HotpotQA sentences after the first often already start with a space, so
        # joining with "" reconstructs the paragraph the dataset authors intended.
        return cls(
            id=doc_id,
            title=title,
            sentences=tuple(sentences),
            text="".join(sentences),
            source_split=source_split,
        )


class Chunk(BaseModel):
    """A contiguous span of a document's sentences, with a stable id."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    doc_id: str
    text: str
    sentence_start: int = Field(ge=0)
    sentence_end: int = Field(ge=0)


class GoldPassage(BaseModel):
    """One HotpotQA supporting-fact sentence, resolved against the corpus."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    title: str
    sent_id: int = Field(ge=0)
    doc_id: str
    text: str


class Question(BaseModel):
    """A labelled HotpotQA question with gold answer and gold passages."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    question: str
    answer: str
    type: str
    level: str
    split: str
    gold_passages: tuple[GoldPassage, ...]
