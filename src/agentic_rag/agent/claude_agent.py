"""Claude tool-calling loop.

Uses the same tools as the local planner. Requires ANTHROPIC_API_KEY.
The key is read by the SDK and is never accepted as an argument.
"""

from __future__ import annotations

import time
from typing import Any

import anthropic

from agentic_rag.agent.loop import MAX_STEPS, TIMEOUT_S, AgentLoop
from agentic_rag.agent.tools import CorpusTools, ToolError
from agentic_rag.agent.trace import TraceStep
from agentic_rag.generation.citations import check_citations
from agentic_rag.generation.claude import DEFAULT_MODEL, AuthenticationFailed, public_error
from agentic_rag.generation.parse import parse_model_text
from agentic_rag.generation.schema import ABSTAIN_TEXT, AnswerResult

CLAUDE_AGENT_SYSTEM = f"""\
Answer the question using the tools. Search the corpus, open a document when a
title looks useful, and use the calculator only for arithmetic.

When you can answer, reply with JSON only:
{{"answer": "...", "cited_chunk_ids": ["..."], "abstain": false}}
Cite only chunk ids returned by the tools. If the sources do not contain the
answer, set abstain true and answer "{ABSTAIN_TEXT}".
"""

TOOL_SPECS = [
    {
        "name": "search_corpus",
        "description": "Search the corpus and return chunk ids with text.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "k": {"type": "integer", "minimum": 1, "maximum": 10},
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_document",
        "description": "Return every chunk of one document, by doc id or title.",
        "input_schema": {
            "type": "object",
            "properties": {"doc_id": {"type": "string"}},
            "required": ["doc_id"],
        },
    },
    {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression with + - * /.",
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    },
]


class ClaudeAgent:
    name = DEFAULT_MODEL

    def __init__(
        self,
        *,
        tools: CorpusTools,
        client: Any = None,
        model: str = DEFAULT_MODEL,
        max_steps: int = MAX_STEPS,
        timeout_s: float = TIMEOUT_S,
    ) -> None:
        self.tools = tools
        self._client = client or anthropic.Anthropic(max_retries=2)
        self.model = model
        self.max_steps = max_steps
        self.timeout_s = timeout_s
        self._helper = AgentLoop(tools=tools, generator=_NoGenerator(), max_steps=max_steps)

    def run(self, question: str) -> tuple[AnswerResult, list[TraceStep]]:
        self.tools.reset()
        trace: list[TraceStep] = []
        started = time.monotonic()
        messages: list[dict] = [{"role": "user", "content": question}]
        input_tokens = 0
        output_tokens = 0
        final_text = ""

        for _step in range(self.max_steps):
            if time.monotonic() - started > self.timeout_s:
                return self._helper._stopped(question, trace, "timeout"), trace
            try:
                response = self._client.messages.create(
                    model=self.model,
                    max_tokens=500,
                    system=CLAUDE_AGENT_SYSTEM,
                    tools=TOOL_SPECS,
                    messages=messages,
                )
            except anthropic.AuthenticationError:
                raise AuthenticationFailed(
                    "Anthropic rejected the API key. The key was not recorded."
                ) from None
            except Exception as exc:
                raise RuntimeError(public_error(exc)) from None

            usage = getattr(response, "usage", None)
            input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
            output_tokens += int(getattr(usage, "output_tokens", 0) or 0)
            tool_uses = [
                block for block in response.content if getattr(block, "type", None) == "tool_use"
            ]
            if not tool_uses:
                final_text = "".join(
                    getattr(block, "text", "")
                    for block in response.content
                    if getattr(block, "type", None) == "text"
                )
                break

            messages.append({"role": "assistant", "content": response.content})
            tool_results = []
            for block in tool_uses:
                call_started = time.monotonic()
                ok = True
                error = None
                try:
                    preview = self._dispatch(block.name, dict(block.input))
                except (ToolError, KeyError, TypeError, ValueError) as exc:
                    preview = ""
                    ok = False
                    error = str(exc)
                trace.append(
                    TraceStep(
                        step=len(trace) + 1,
                        tool=block.name,
                        arguments=dict(block.input),
                        ok=ok,
                        result_preview=preview[:180],
                        elapsed_ms=(time.monotonic() - call_started) * 1000,
                        error=error,
                    )
                )
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": error or preview,
                    }
                )
            messages.append({"role": "user", "content": tool_results})
        else:
            return self._helper._stopped(question, trace, "max_steps"), trace

        retrieved = list(self.tools.seen.values())
        draft = parse_model_text(final_text, [chunk.chunk_id for chunk in retrieved])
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
            generator=self.model,
            raw_model_output=final_text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        return result, trace

    def _dispatch(self, name: str, arguments: dict) -> str:
        if name == "search_corpus":
            hits = self.tools.search_corpus(arguments["query"], int(arguments.get("k", 5)))
            return "\n".join(f"[id={hit.chunk_id}] {hit.text}" for hit in hits)
        if name == "get_document":
            hits = self.tools.get_document(str(arguments["doc_id"]))
            return "\n".join(f"[id={hit.chunk_id}] {hit.text}" for hit in hits)
        if name == "calculator":
            return self.tools.calculator(str(arguments["expression"]))
        raise ToolError(f"unknown tool: {name}")


class _NoGenerator:
    name = "unused"

    def generate(self, question, chunks):
        raise RuntimeError("ClaudeAgent does not use the single-shot generator")
