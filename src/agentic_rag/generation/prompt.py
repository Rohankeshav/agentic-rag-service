"""Prompts that ask the generator to answer and to cite chunk ids."""

from __future__ import annotations

from agentic_rag.generation.schema import ABSTAIN_TEXT, RetrievedChunk

# Chunk text is capped so a local 1024-token model still sees every retrieved id.
LOCAL_CHUNK_CHARS = 280

CLAUDE_SYSTEM = f"""\
You answer questions using only the sources in the user message.

Return JSON with:
- answer: a short answer copied from the sources when possible
- cited_chunk_ids: the source ids that support the answer
- abstain: true when the sources do not contain the answer

Rules:
- Cite only ids that appear in the sources. Copy each id exactly.
- If you abstain, set answer to "{ABSTAIN_TEXT}", cited_chunk_ids to [], and abstain to true.
- Do not use knowledge that is not in the sources.
- Keep the answer short. Do not explain.
"""


def format_sources(chunks: list[RetrievedChunk], *, max_chars: int | None = None) -> str:
    lines = []
    for chunk in chunks:
        text = " ".join(chunk.text.split())
        if max_chars is not None and len(text) > max_chars:
            text = text[:max_chars].rstrip() + "..."
        lines.append(f"[id={chunk.chunk_id}] {text}")
    return "\n".join(lines)


def claude_user_message(question: str, chunks: list[RetrievedChunk]) -> str:
    return f"Question: {question}\n\nSources:\n{format_sources(chunks)}"


def local_answer_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    sources = format_sources(chunks, max_chars=LOCAL_CHUNK_CHARS)
    return (
        "Answer the question with a short span from the sources. "
        f"If the sources do not contain the answer, reply exactly: {ABSTAIN_TEXT}\n"
        f"Question: {question}\n"
        f"Sources:\n{sources}\n"
        "Answer:"
    )


def local_cite_prompt(question: str, answer: str, chunks: list[RetrievedChunk]) -> str:
    sources = format_sources(chunks, max_chars=LOCAL_CHUNK_CHARS)
    return (
        "List the source ids that support the answer. "
        "Copy ids exactly, separated by commas. "
        "If none support the answer, reply exactly: none\n"
        f"Question: {question}\n"
        f"Answer: {answer}\n"
        f"Sources:\n{sources}\n"
        "Ids:"
    )
