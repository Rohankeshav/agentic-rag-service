from agentic_rag.corpus.chunking import chunk_document, chunk_documents
from agentic_rag.models import Document


def _doc(*sentences: str, doc_id: str = "doc") -> Document:
    return Document.from_sentences(
        doc_id=doc_id,
        title="Doc",
        sentences=list(sentences),
        source_split="validation",
    )


def test_chunk_ids_are_stable_and_indexed() -> None:
    doc = _doc("AAAA ", "BBBB ", "CCCC")
    chunks = chunk_document(doc, max_chars=10)
    # "AAAA " + "BBBB " == 10 chars, so the first two sentences pack together.
    assert [c.id for c in chunks] == ["doc::c0000", "doc::c0001"]
    assert chunks[0].sentence_start == 0
    assert chunks[0].sentence_end == 2
    assert chunks[1].text == "CCCC"


def test_sentences_are_never_split() -> None:
    long = "x" * 50
    doc = _doc(long, " short")
    chunks = chunk_document(doc, max_chars=20)
    assert chunks[0].text == long
    assert long in chunks[0].text
    assert all(len(c.text) >= 1 for c in chunks)


def test_packing_fills_window() -> None:
    doc = _doc("aa", "bb", "cc", "dd")
    chunks = chunk_document(doc, max_chars=4)
    # "aa"+"bb" == 4, then "cc"+"dd" == 4
    assert len(chunks) == 2
    assert chunks[0].text == "aabb"
    assert chunks[1].text == "ccdd"


def test_chunk_documents_preserves_order() -> None:
    docs = [_doc("a", doc_id="a"), _doc("b", doc_id="b")]
    chunks = chunk_documents(docs, max_chars=100)
    assert [c.id for c in chunks] == ["a::c0000", "b::c0000"]


def test_max_chars_must_be_positive() -> None:
    doc = _doc("a")
    try:
        chunk_document(doc, max_chars=0)
        raised = False
    except ValueError:
        raised = True
    assert raised
