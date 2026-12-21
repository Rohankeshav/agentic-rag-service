"""Single-shot cited answering: retrieve, maybe abstain, generate, check citations."""

from __future__ import annotations

from agentic_rag.generation.cache import GenerationCache, cache_key
from agentic_rag.generation.citations import check_citations
from agentic_rag.generation.claude import Generator
from agentic_rag.generation.schema import ABSTAIN_TEXT, AnswerDraft, AnswerResult, RetrievedChunk
from agentic_rag.models import Chunk
from agentic_rag.retrieval.embed import Embedder
from agentic_rag.retrieval.search import DenseIndex, tokenize

# Below the lowest dev top-1 cosine (0.3966408669948578). Chosen so the gate
# does not abstain on the dev questions. Not retuned on test answers.
MIN_DENSE_SCORE = 0.39
DEFAULT_TOP_K = 5

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "to",
        "for",
        "and",
        "or",
        "is",
        "was",
        "were",
        "are",
        "be",
        "by",
        "with",
        "from",
        "that",
        "this",
        "which",
        "what",
        "who",
        "whom",
        "whose",
        "when",
        "where",
        "why",
        "how",
        "did",
        "does",
        "do",
        "as",
        "at",
        "it",
        "its",
    }
)


def content_tokens(text: str) -> set[str]:
    return {token for token in tokenize(text) if token not in _STOPWORDS}


def retrieval_is_weak(
    question: str,
    hits: list[tuple[Chunk, float]],
    *,
    min_dense_score: float = MIN_DENSE_SCORE,
) -> str | None:
    """Return an abstain reason when retrieval looks too weak to answer."""
    if not hits:
        return "no_hits"
    if hits[0][1] < min_dense_score:
        return "low_score"
    q_tokens = content_tokens(question)
    if q_tokens and not any(q_tokens & content_tokens(chunk.text) for chunk, _score in hits):
        return "no_lexical_overlap"
    return None


def _to_retrieved(hits: list[tuple[Chunk, float]]) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(chunk_id=chunk.id, text=chunk.text, score=score) for chunk, score in hits
    ]


class AnswerPipeline:
    def __init__(
        self,
        *,
        dense: DenseIndex,
        embedder: Embedder,
        generator: Generator,
        cache: GenerationCache | None = None,
        top_k: int = DEFAULT_TOP_K,
        min_dense_score: float = MIN_DENSE_SCORE,
    ) -> None:
        self.dense = dense
        self.embedder = embedder
        self.generator = generator
        self.cache = cache
        self.top_k = top_k
        self.min_dense_score = min_dense_score

    def retrieve(self, question: str) -> list[tuple[Chunk, float]]:
        vector = self.embedder.embed([question])[0]
        return self.dense.search(vector, self.top_k)

    def answer(self, question: str) -> AnswerResult:
        hits = self.retrieve(question)
        retrieved = _to_retrieved(hits)
        reason = retrieval_is_weak(question, hits, min_dense_score=self.min_dense_score)
        if reason is not None:
            return AnswerResult(
                question=question,
                answer=ABSTAIN_TEXT,
                cited_chunk_ids=[],
                abstained=True,
                abstain_reason=reason,
                citation_ok=True,
                invalid_cited_chunk_ids=[],
                retrieved=retrieved,
                generator=self.generator.name,
            )

        draft, raw, input_tokens, output_tokens, cache_hit = self._generate(question, retrieved)
        check = check_citations(
            draft.cited_chunk_ids,
            [chunk.chunk_id for chunk in retrieved],
            abstained=draft.abstain,
        )
        answer = ABSTAIN_TEXT if draft.abstain else draft.answer
        return AnswerResult(
            question=question,
            answer=answer,
            cited_chunk_ids=check.accepted_ids if not draft.abstain else [],
            abstained=draft.abstain,
            abstain_reason="model" if draft.abstain else None,
            citation_ok=check.ok,
            invalid_cited_chunk_ids=check.invalid_ids,
            retrieved=retrieved,
            generator=self.generator.name,
            raw_model_output=raw,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_hit=cache_hit,
        )

    def _generate(
        self, question: str, retrieved: list[RetrievedChunk]
    ) -> tuple[AnswerDraft, str, int, int, bool]:
        key = None
        if self.cache is not None:
            key = cache_key(
                {
                    "generator": self.generator.name,
                    "question": question,
                    "chunks": [chunk.chunk_id for chunk in retrieved],
                }
            )
            cached = self.cache.get(key)
            if cached is not None:
                draft = AnswerDraft.model_validate(cached["draft"])
                return (
                    draft,
                    cached.get("raw", ""),
                    int(cached.get("input_tokens", 0)),
                    int(cached.get("output_tokens", 0)),
                    True,
                )
        draft, raw, input_tokens, output_tokens = self.generator.generate(question, retrieved)
        if self.cache is not None and key is not None:
            self.cache.put(
                key,
                {
                    "draft": draft.model_dump(),
                    "raw": raw,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                },
            )
        return draft, raw, input_tokens, output_tokens, False
