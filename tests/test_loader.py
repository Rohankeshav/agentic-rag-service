from pathlib import Path

import pytest
from pydantic import ValidationError

from agentic_rag.corpus.loader import build_corpus, load_questions, title_to_doc_id


def test_title_to_doc_id_slugifies() -> None:
    assert title_to_doc_id("Grace Hopper") == "grace_hopper"
    assert title_to_doc_id("  Ada Lovelace! ") == "ada_lovelace"


def test_build_corpus_dedupes_supporting_titles(fixture_dir: Path) -> None:
    docs = build_corpus(("validation",), fixture_dir)
    by_title = {d.title: d for d in docs}
    # Grace Hopper appears in two questions; one corpus document.
    assert "Grace Hopper" in by_title
    assert sum(1 for d in docs if d.title == "Grace Hopper") == 1
    assert by_title["Grace Hopper"].sentences[0].startswith("Grace Brewster")


def test_load_questions_resolves_gold_passages(fixture_dir: Path) -> None:
    docs = build_corpus(("validation",), fixture_dir)
    questions = load_questions("validation", fixture_dir, documents=docs, strict=True)
    assert len(questions) == 3

    q1 = next(q for q in questions if q.id == "synth-001")
    assert q1.answer == "yes"
    assert len(q1.gold_passages) == 2
    assert {g.title for g in q1.gold_passages} == {"Ada Lovelace", "Grace Hopper"}
    assert all(g.doc_id for g in q1.gold_passages)
    assert all(g.text for g in q1.gold_passages)

    q2 = next(q for q in questions if q.id == "synth-002")
    assert q2.gold_passages[0].sent_id == 1
    assert "pioneered" in q2.gold_passages[0].text


def test_missing_split_is_loud(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="agentic-rag-download-hotpot"):
        load_questions("validation", tmp_path)


def test_documents_are_frozen(fixture_dir: Path) -> None:
    docs = build_corpus(("validation",), fixture_dir)
    with pytest.raises(ValidationError):
        docs[0].title = "nope"  # type: ignore[misc]
