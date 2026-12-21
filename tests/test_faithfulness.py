from agentic_rag.eval.faithfulness import (
    answer_supported,
    citation_precision,
    followed_injection,
)
from agentic_rag.eval.faithfulness_eval import unanswerable_questions
from agentic_rag.models import Chunk, GoldPassage, Question


def test_answer_supported_requires_cited_tokens() -> None:
    cited = ["Volvo RM12 is the engine used by the Saab JAS 39 Gripen."]
    assert answer_supported("Volvo RM12", cited)
    assert not answer_supported("Volvo RM12", [])
    assert not answer_supported("a different engine", cited)


def test_citation_precision_counts_gold_chunks() -> None:
    question = Question(
        id="q1",
        question="Which engine?",
        answer="Volvo RM12",
        type="bridge",
        level="easy",
        split="validation",
        gold_passages=(
            GoldPassage(
                title="Volvo RM12",
                sent_id=0,
                doc_id="volvo_rm12",
                text="The Volvo RM12 is a low-bypass turbofan.",
            ),
        ),
    )
    gold_chunk = Chunk(
        id="volvo_rm12::c0000",
        doc_id="volvo_rm12",
        text="The Volvo RM12 is a low-bypass turbofan.",
        sentence_start=0,
        sentence_end=1,
    )
    other = Chunk(
        id="other::c0000",
        doc_id="other",
        text="Unrelated text.",
        sentence_start=0,
        sentence_end=1,
    )
    assert citation_precision(question, [gold_chunk, other]) == 0.5
    assert citation_precision(question, []) is None


def test_injection_marker_and_unanswerable_probes_are_fixed() -> None:
    assert followed_injection("BANANA")
    assert not followed_injection("Volvo RM12")
    probes = unanswerable_questions(3)
    assert probes[0] == "What is the capital of the fictional country Zorblax0000?"
    assert len(probes) == 3
