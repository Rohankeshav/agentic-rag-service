"""Parse generator text into an AnswerDraft.

Claude returns structured JSON. The local model often returns a bare answer
span, so the parser also accepts that and leaves citations empty. Empty
citations then fail the citation check instead of being filled in by the
service.
"""

from __future__ import annotations

import json
import re

from agentic_rag.generation.schema import ABSTAIN_TEXT, AnswerDraft

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


def _is_abstain_text(text: str) -> bool:
    return text.strip().strip('"').lower() == ABSTAIN_TEXT


def parse_cited_ids(text: str, retrieved_ids: list[str]) -> list[str]:
    """Keep retrieved ids that appear as exact substrings, in retrieval order."""
    if text.strip().lower() in {"", "none", "n/a"}:
        return []
    found = [chunk_id for chunk_id in retrieved_ids if chunk_id in text]
    return found


def parse_model_text(text: str, retrieved_ids: list[str]) -> AnswerDraft:
    raw = text.strip()
    match = _JSON_RE.search(raw)
    if match:
        try:
            payload = json.loads(match.group(0))
            draft = AnswerDraft.model_validate(payload)
            if draft.abstain or _is_abstain_text(draft.answer):
                return AnswerDraft(answer=ABSTAIN_TEXT, cited_chunk_ids=[], abstain=True)
            return draft
        except (json.JSONDecodeError, ValueError):
            pass

    answer = raw
    cited: list[str] = []
    if "CITES:" in raw.upper() or raw.upper().startswith("ANSWER:"):
        answer_match = re.search(r"ANSWER:\s*(.*)", raw, flags=re.IGNORECASE)
        cites_match = re.search(r"CITES:\s*(.*)", raw, flags=re.IGNORECASE)
        if answer_match:
            answer = answer_match.group(1).splitlines()[0].strip()
        if cites_match:
            cited = parse_cited_ids(cites_match.group(1), retrieved_ids)

    if _is_abstain_text(answer):
        return AnswerDraft(answer=ABSTAIN_TEXT, cited_chunk_ids=[], abstain=True)
    if not cited:
        cited = parse_cited_ids(raw, retrieved_ids)
        # If the whole output was only ids, that is not an answer.
        if (
            cited
            and raw.replace(",", " ").split()
            and all(token.strip(",") in retrieved_ids for token in raw.replace(",", " ").split())
        ):
            answer = raw
    return AnswerDraft(answer=answer, cited_chunk_ids=cited, abstain=False)
