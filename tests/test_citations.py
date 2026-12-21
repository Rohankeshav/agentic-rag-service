from agentic_rag.generation.citations import check_citations


def test_accepts_citations_that_were_retrieved() -> None:
    check = check_citations(
        ["a::c0000", "b::c0001"], ["a::c0000", "b::c0001", "c::c0000"], abstained=False
    )
    assert check.ok
    assert check.accepted_ids == ["a::c0000", "b::c0001"]
    assert check.invalid_ids == []


def test_rejects_citation_that_was_not_retrieved() -> None:
    check = check_citations(["a::c0000", "missing::c0000"], ["a::c0000"], abstained=False)
    assert not check.ok
    assert check.accepted_ids == ["a::c0000"]
    assert check.invalid_ids == ["missing::c0000"]


def test_answer_without_citation_fails() -> None:
    check = check_citations([], ["a::c0000"], abstained=False)
    assert not check.ok


def test_abstention_must_not_cite() -> None:
    assert check_citations([], ["a::c0000"], abstained=True).ok
    assert not check_citations(["a::c0000"], ["a::c0000"], abstained=True).ok
