from pathlib import Path

from agentic_rag.corpus.chunking import chunk_documents
from agentic_rag.corpus.gold_check import check_gold_passages, run_check
from agentic_rag.corpus.loader import build_corpus, load_questions
from agentic_rag.models import Chunk, GoldPassage, Question


def test_fixture_gold_passages_are_fully_covered(fixture_dir: Path) -> None:
    result = run_check(fixture_dir, split="validation", max_chars=800)
    assert result.ok
    assert result.questions == 3
    assert result.gold_passages == 5  # 2 + 2 + 1
    assert result.covered == 5
    assert result.chunks >= result.documents


def test_missing_chunk_is_reported() -> None:
    question = Question(
        id="q",
        question="?",
        answer="a",
        type="bridge",
        level="easy",
        split="validation",
        gold_passages=(GoldPassage(title="T", sent_id=0, doc_id="missing", text="gold sentence"),),
    )
    result = check_gold_passages([question], chunks=[])
    assert not result.ok
    assert result.missing[0].reason == "no chunks for document"


def test_text_mismatch_is_reported() -> None:
    question = Question(
        id="q",
        question="?",
        answer="a",
        type="bridge",
        level="easy",
        split="validation",
        gold_passages=(GoldPassage(title="T", sent_id=0, doc_id="doc", text="expected"),),
    )
    chunk = Chunk(
        id="doc::c0000",
        doc_id="doc",
        text="something else",
        sentence_start=0,
        sentence_end=1,
    )
    result = check_gold_passages([question], chunks=[chunk])
    assert not result.ok
    assert "mismatch" in result.missing[0].reason or "not found" in result.missing[0].reason


def test_small_max_chars_still_covers_fixture(fixture_dir: Path) -> None:
    docs = build_corpus(("validation",), fixture_dir)
    questions = load_questions("validation", fixture_dir, documents=docs, strict=True)
    chunks = chunk_documents(docs, max_chars=40)
    result = check_gold_passages(questions, chunks, max_chars=40)
    assert result.ok, result.missing


def test_skipped_source_facts_are_reported_separately() -> None:
    from agentic_rag.corpus.loader import SkippedGoldFact

    question = Question(
        id="q",
        question="?",
        answer="a",
        type="bridge",
        level="easy",
        split="validation",
        gold_passages=(GoldPassage(title="T", sent_id=0, doc_id="doc", text="hello"),),
    )
    chunk = Chunk(
        id="doc::c0000",
        doc_id="doc",
        text="hello",
        sentence_start=0,
        sentence_end=1,
    )
    skipped = (
        SkippedGoldFact(
            question_id="q",
            title="T",
            sent_id=902,
            reason="sent_id out of range for title (len=5)",
        ),
    )
    result = check_gold_passages(
        [question],
        chunks=[chunk],
        skipped_source_facts=skipped,
    )
    assert result.ok
    assert len(result.skipped_source_facts) == 1
