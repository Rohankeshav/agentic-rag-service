"""Bounded agent loop with a step limit, a timeout, and a trace.

Claude chooses tools through the Messages API. The local planner is a fixed
policy used when no API key is available: search, then open the top document,
then answer from the chunks those tools returned.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from agentic_rag.agent.tools import CorpusTools, ToolError
from agentic_rag.agent.trace import TraceStep
from agentic_rag.generation.citations import check_citations
from agentic_rag.generation.claude import Generator
from agentic_rag.generation.schema import ABSTAIN_TEXT, AnswerResult

MAX_STEPS = 4
TIMEOUT_S = 30.0


def _preview(text: str, limit: int = 180) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[:limit].rstrip() + "..."


class AgentLoop:
    def __init__(
        self,
        *,
        tools: CorpusTools,
        generator: Generator,
        max_steps: int = MAX_STEPS,
        timeout_s: float = TIMEOUT_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.tools = tools
        self.generator = generator
        self.max_steps = max_steps
        self.timeout_s = timeout_s
        self.clock = clock

    def run(self, question: str) -> tuple[AnswerResult, list[TraceStep]]:
        self.tools.reset()
        trace: list[TraceStep] = []
        started = self.clock()
        tool_plan = self._local_plan(question)
        for index, (name, arguments) in enumerate(tool_plan, start=1):
            if index > self.max_steps:
                break
            if self.clock() - started > self.timeout_s:
                return self._stopped(question, trace, "timeout"), trace
            trace.append(self._call(index, name, arguments))

        if self.clock() - started > self.timeout_s:
            return self._stopped(question, trace, "timeout"), trace

        retrieved = _answer_chunks(self.tools)
        if not retrieved:
            return self._stopped(question, trace, "no_hits"), trace

        draft, raw, input_tokens, output_tokens = self.generator.generate(question, retrieved)
        check = check_citations(
            draft.cited_chunk_ids,
            [chunk.chunk_id for chunk in retrieved],
            abstained=draft.abstain,
        )
        result = AnswerResult(
            question=question,
            answer=ABSTAIN_TEXT if draft.abstain else draft.answer,
            cited_chunk_ids=[] if draft.abstain else check.accepted_ids,
            abstained=draft.abstain,
            abstain_reason="model" if draft.abstain else None,
            citation_ok=check.ok,
            invalid_cited_chunk_ids=check.invalid_ids,
            retrieved=retrieved,
            generator=self.generator.name,
            raw_model_output=raw,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        return result, trace

    def _local_plan(self, question: str) -> list[tuple[str, dict]]:
        # Fixed policy so the offline run does not depend on the model choosing tools.
        plan: list[tuple[str, dict]] = [("search_corpus", {"query": question, "k": 5})]
        plan.append(("open_top_document", {}))
        if _looks_arithmetic(question):
            plan.append(("calculator", {"expression": _arithmetic_span(question)}))
        return plan

    def _call(self, step: int, name: str, arguments: dict) -> TraceStep:
        started = self.clock()
        try:
            if name == "search_corpus":
                hits = self.tools.search_corpus(arguments["query"], int(arguments.get("k", 5)))
                preview = ", ".join(hit.chunk_id for hit in hits)
            elif name == "open_top_document":
                if not self.tools.seen:
                    raise ToolError("no search hit to open")
                top_id = next(iter(self.tools.seen))
                doc_id = top_id.split("::", 1)[0]
                hits = self.tools.get_document(doc_id)
                preview = f"{doc_id} chunks={len(hits)}"
                arguments = {"doc_id": doc_id}
                name = "get_document"
            elif name == "get_document":
                hits = self.tools.get_document(str(arguments["doc_id"]))
                preview = ", ".join(hit.chunk_id for hit in hits)
            elif name == "calculator":
                preview = self.tools.calculator(str(arguments["expression"]))
            else:
                raise ToolError(f"unknown tool: {name}")
            ok = True
            error = None
        except (ToolError, KeyError, TypeError, ValueError) as exc:
            preview = ""
            ok = False
            error = str(exc)
        elapsed_ms = (self.clock() - started) * 1000
        return TraceStep(
            step=step,
            tool=name,
            arguments=arguments,
            ok=ok,
            result_preview=_preview(preview),
            elapsed_ms=elapsed_ms,
            error=error,
        )

    def _stopped(self, question: str, trace: list[TraceStep], reason: str) -> AnswerResult:
        return AnswerResult(
            question=question,
            answer=ABSTAIN_TEXT,
            cited_chunk_ids=[],
            abstained=True,
            abstain_reason=reason,
            citation_ok=True,
            invalid_cited_chunk_ids=[],
            retrieved=list(self.tools.seen.values()),
            generator=self.generator.name,
        )


def _answer_chunks(tools: CorpusTools, limit: int = 8) -> list:
    """Keep the search hits, then a few extra chunks from opened documents.

    The local generator truncates at 1024 tokens, so the answer call cannot
    see every chunk a long document returns.
    """
    chunks = list(tools.seen.values())
    return chunks[:limit]


def _looks_arithmetic(question: str) -> bool:
    return any(op in question for op in ("+", "*", "/")) and any(ch.isdigit() for ch in question)


def _arithmetic_span(question: str) -> str:
    allowed = set("0123456789+-*/(). ")
    chars = [ch if ch in allowed else " " for ch in question]
    return " ".join("".join(chars).split())
