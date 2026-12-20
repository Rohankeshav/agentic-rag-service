import numpy as np

from agentic_rag.agent.loop import AgentLoop
from agentic_rag.agent.tools import CorpusTools
from agentic_rag.generation.schema import AnswerDraft, RetrievedChunk
from agentic_rag.models import Chunk, Document
from agentic_rag.retrieval.search import DenseIndex


class ScriptedGenerator:
    name = "scripted"

    def generate(self, question: str, chunks: list[RetrievedChunk]):
        cited = [chunks[0].chunk_id] if chunks else []
        draft = AnswerDraft(answer="The Marvelous Land of Oz", cited_chunk_ids=cited)
        return draft, draft.model_dump_json(), 0, 0


class FixedEmbedder:
    dim = 2
    name = "fixed"

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)


def _tools() -> CorpusTools:
    chunks = [
        Chunk(
            id="return_to_oz::c0000",
            doc_id="return_to_oz",
            text="Return to Oz is a 1985 film.",
            sentence_start=0,
            sentence_end=1,
        ),
        Chunk(
            id="return_to_oz::c0001",
            doc_id="return_to_oz",
            text="It is loosely based on The Marvelous Land of Oz.",
            sentence_start=1,
            sentence_end=2,
        ),
    ]
    documents = [
        Document.from_sentences(
            doc_id="return_to_oz",
            title="Return to Oz",
            sentences=[
                "Return to Oz is a 1985 film.",
                " It is loosely based on The Marvelous Land of Oz.",
            ],
            source_split="validation",
        )
    ]
    embeddings = np.array([[1.0, 0.0], [0.9, 0.1]], dtype=np.float32)
    # Normalize so cosine search is defined.
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    return CorpusTools(
        dense=DenseIndex(chunks, embeddings.astype(np.float32)),
        embedder=FixedEmbedder(),
        chunks=chunks,
        documents=documents,
    )


def test_agent_searches_then_opens_the_top_document() -> None:
    loop = AgentLoop(tools=_tools(), generator=ScriptedGenerator(), timeout_s=5)
    result, trace = loop.run("Which book is Return to Oz based on?")
    assert [step.tool for step in trace] == ["search_corpus", "get_document"]
    assert all(step.ok for step in trace)
    assert result.answer == "The Marvelous Land of Oz"
    assert result.citation_ok
    assert "return_to_oz::c0001" in {chunk.chunk_id for chunk in result.retrieved}
    assert len(result.retrieved) <= 8


def test_agent_stops_when_the_timeout_has_passed() -> None:
    ticks = iter([0.0, 10.0])

    def clock() -> float:
        return next(ticks, 10.0)

    loop = AgentLoop(tools=_tools(), generator=ScriptedGenerator(), timeout_s=1, clock=clock)
    result, trace = loop.run("Which book is Return to Oz based on?")
    assert result.abstained
    assert result.abstain_reason == "timeout"
    assert trace == []


def test_agent_respects_max_steps() -> None:
    loop = AgentLoop(tools=_tools(), generator=ScriptedGenerator(), max_steps=1, timeout_s=5)
    _result, trace = loop.run("Which book is Return to Oz based on?")
    assert len(trace) == 1
    assert trace[0].tool == "search_corpus"
