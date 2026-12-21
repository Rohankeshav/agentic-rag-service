from agentic_rag.models import Chunk
from agentic_rag.retrieval.embed import HashEmbedder
from agentic_rag.retrieval.search import Bm25Index, DenseIndex, embed_chunks


def _chunks() -> list[Chunk]:
    return [
        Chunk(
            id="ada::c0000",
            doc_id="ada",
            text="Ada Lovelace wrote notes on the Analytical Engine.",
            sentence_start=0,
            sentence_end=1,
        ),
        Chunk(
            id="grace::c0000",
            doc_id="grace",
            text="Grace Hopper developed COBOL and worked on compilers.",
            sentence_start=0,
            sentence_end=1,
        ),
        Chunk(
            id="univac::c0000",
            doc_id="univac",
            text="UNIVAC was an early commercial computer.",
            sentence_start=0,
            sentence_end=1,
        ),
    ]


def test_bm25_ranks_keyword_match_first() -> None:
    index = Bm25Index(_chunks())
    hits = index.search("Grace Hopper COBOL", k=2)
    assert hits[0][0].id == "grace::c0000"


def test_dense_hash_embedder_returns_k() -> None:
    chunks = _chunks()
    embedder = HashEmbedder()
    dense = DenseIndex(chunks, embed_chunks(embedder, chunks))
    query = embedder.embed(["Who developed COBOL?"])[0]
    hits = dense.search(query, k=2)
    assert len(hits) == 2
    assert hits[0][1] >= hits[1][1]


def test_search_rejects_bad_k() -> None:
    index = Bm25Index(_chunks())
    try:
        index.search("x", k=0)
        raised = False
    except ValueError:
        raised = True
    assert raised
