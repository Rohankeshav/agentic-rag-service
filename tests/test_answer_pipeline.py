import numpy as np

from agentic_rag.generation.extractive import ExtractiveGenerator
from agentic_rag.generation.pipeline import AnswerPipeline
from agentic_rag.generation.schema import AnswerDraft, RetrievedChunk
from agentic_rag.models import Chunk
from agentic_rag.retrieval.search import DenseIndex


class ScriptedGenerator:
    name = "scripted"

    def __init__(self, draft: AnswerDraft) -> None:
        self.draft = draft
        self.calls = 0

    def generate(self, question: str, chunks: list[RetrievedChunk]):
        self.calls += 1
        return self.draft, self.draft.model_dump_json(), 0, 0


class FixedEmbedder:
    dim = 2
    name = "fixed"

    def __init__(self, vector: list[float]) -> None:
        self.vector = np.array(vector, dtype=np.float32)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.stack([self.vector for _ in texts])


def _index() -> DenseIndex:
    chunks = [
        Chunk(
            id="oz::c0000",
            doc_id="oz",
            text="Return to Oz is loosely based on The Marvelous Land of Oz.",
            sentence_start=0,
            sentence_end=1,
        ),
        Chunk(
            id="other::c0000",
            doc_id="other",
            text="Unrelated paragraph about volcanoes.",
            sentence_start=0,
            sentence_end=1,
        ),
    ]
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    return DenseIndex(chunks, embeddings)


def test_pipeline_keeps_answer_and_accepts_retrieved_citation() -> None:
    generator = ScriptedGenerator(
        AnswerDraft(
            answer="The Marvelous Land of Oz",
            cited_chunk_ids=["oz::c0000"],
            abstain=False,
        )
    )
    pipeline = AnswerPipeline(
        dense=_index(),
        embedder=FixedEmbedder([1.0, 0.0]),
        generator=generator,
        min_dense_score=0.5,
    )
    result = pipeline.answer("Which book is Return to Oz based on?")
    assert result.answer == "The Marvelous Land of Oz"
    assert result.citation_ok
    assert result.cited_chunk_ids == ["oz::c0000"]
    assert not result.abstained
    assert generator.calls == 1


def test_pipeline_flags_citation_that_was_not_retrieved() -> None:
    generator = ScriptedGenerator(
        AnswerDraft(answer="somewhere", cited_chunk_ids=["not-retrieved::c0000"], abstain=False)
    )
    pipeline = AnswerPipeline(
        dense=_index(),
        embedder=FixedEmbedder([1.0, 0.0]),
        generator=generator,
        top_k=1,
        min_dense_score=0.5,
    )
    result = pipeline.answer("Which book is Return to Oz based on?")
    assert not result.citation_ok
    assert result.invalid_cited_chunk_ids == ["not-retrieved::c0000"]
    assert result.cited_chunk_ids == []


def test_pipeline_abstains_when_retrieval_score_is_weak() -> None:
    generator = ScriptedGenerator(
        AnswerDraft(answer="should not run", cited_chunk_ids=["oz::c0000"], abstain=False)
    )
    pipeline = AnswerPipeline(
        dense=_index(),
        embedder=FixedEmbedder([0.0, 1.0]),
        generator=generator,
        top_k=1,
        min_dense_score=1.1,
    )
    result = pipeline.answer("Which book is Return to Oz based on?")
    assert result.abstained
    assert result.abstain_reason == "low_score"
    assert result.answer == "not in the sources"
    assert generator.calls == 0


def test_extractive_generator_cites_a_retrieved_chunk() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id="oz::c0000",
            text="Return to Oz is loosely based on The Marvelous Land of Oz.",
            score=0.9,
        )
    ]
    draft, _raw, _inp, _out = ExtractiveGenerator().generate(
        "Which book is Return to Oz based on?", chunks
    )
    assert draft.cited_chunk_ids == ["oz::c0000"]
    assert "Oz" in draft.answer
