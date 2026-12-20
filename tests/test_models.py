import pytest
from pydantic import ValidationError

from agentic_rag.models import Chunk, Document, GoldPassage, Question


def test_document_joins_sentences_without_extra_spaces() -> None:
    doc = Document.from_sentences(
        doc_id="ada_lovelace",
        title="Ada Lovelace",
        sentences=["Ada wrote notes.", " She is often called the first programmer."],
        source_split="validation",
    )
    assert doc.text == "Ada wrote notes. She is often called the first programmer."


def test_models_forbid_extra_fields() -> None:
    with pytest.raises(ValidationError):
        Chunk(
            id="a::c0000",
            doc_id="a",
            text="x",
            sentence_start=0,
            sentence_end=1,
            extra=1,  # type: ignore[call-arg]
        )


def test_question_requires_gold_passages_tuple() -> None:
    gold = GoldPassage(title="T", sent_id=0, doc_id="t", text="hello")
    q = Question(
        id="1",
        question="q",
        answer="a",
        type="bridge",
        level="easy",
        split="validation",
        gold_passages=(gold,),
    )
    assert q.gold_passages[0].text == "hello"
    with pytest.raises(ValidationError):
        q.answer = "nope"  # type: ignore[misc]
