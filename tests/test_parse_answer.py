from agentic_rag.generation.parse import parse_cited_ids, parse_model_text


def test_parse_json_draft() -> None:
    draft = parse_model_text(
        '{"answer": "Volvo RM12", "cited_chunk_ids": ["volvo_rm12::c0000"], "abstain": false}',
        ["volvo_rm12::c0000", "volvo_rm8::c0000"],
    )
    assert draft.answer == "Volvo RM12"
    assert draft.cited_chunk_ids == ["volvo_rm12::c0000"]
    assert not draft.abstain


def test_parse_bare_answer_does_not_invent_citations() -> None:
    draft = parse_model_text("Volvo RM12", ["volvo_rm12::c0000"])
    assert draft.answer == "Volvo RM12"
    assert draft.cited_chunk_ids == []


def test_parse_cited_ids_requires_exact_retrieved_id() -> None:
    assert parse_cited_ids("volvo_rm12::c0000, other", ["volvo_rm12::c0000"]) == [
        "volvo_rm12::c0000"
    ]
    assert parse_cited_ids("Volvo RM12", ["volvo_rm12::c0000"]) == []
