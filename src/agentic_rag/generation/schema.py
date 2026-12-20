"""Shapes for retrieval hits and cited answers."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

ABSTAIN_TEXT = "not in the sources"


class AnswerDraft(BaseModel):
    """Structured model output before the service checks citations."""

    model_config = ConfigDict(extra="forbid")

    answer: str
    cited_chunk_ids: list[str] = Field(default_factory=list)
    abstain: bool = False


class RetrievedChunk(BaseModel):
    """One chunk the retriever returned, with its score."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: str
    text: str
    score: float


class AnswerResult(BaseModel):
    """Service response for one question.

    `citation_ok` is false when the model cited an id that was not retrieved,
    or answered without citing anything. The answer text is still returned so
    evaluation can score it separately from the citation check.
    """

    model_config = ConfigDict(extra="forbid")

    question: str
    answer: str
    cited_chunk_ids: list[str]
    abstained: bool
    abstain_reason: str | None
    citation_ok: bool
    invalid_cited_chunk_ids: list[str]
    retrieved: list[RetrievedChunk]
    generator: str
    raw_model_output: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cache_hit: bool = False
