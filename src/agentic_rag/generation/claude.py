"""Claude generator with structured cited-answer output.

The API key is read by the SDK from ANTHROPIC_API_KEY. This module never
accepts the key as an argument. Error text is scrubbed before it is stored.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Any, Protocol

import anthropic
from pydantic import ValidationError

from agentic_rag.generation.prompt import CLAUDE_SYSTEM, claude_user_message
from agentic_rag.generation.schema import AnswerDraft, RetrievedChunk

DEFAULT_MODEL = "claude-haiku-4-5"
MAX_TOKENS = 400
MAX_ATTEMPTS = 3
TRANSIENT_STATUS = frozenset({408, 409, 429, 500, 502, 503, 529})
_SECRET = re.compile(r"sk-ant-[A-Za-z0-9_\-]+")


class AuthenticationFailed(Exception):
    """The API rejected the credentials. The message contains no key."""


class Generator(Protocol):
    name: str

    def generate(
        self, question: str, chunks: list[RetrievedChunk]
    ) -> tuple[AnswerDraft, str, int, int]:
        """Return draft, raw text, input tokens, output tokens."""


def public_error(exc: BaseException) -> str:
    text = _SECRET.sub("sk-ant-REDACTED", f"{type(exc).__name__}: {exc}")
    return text[:300]


def is_transient(exc: BaseException) -> bool:
    if isinstance(exc, anthropic.APIConnectionError):
        return True
    return getattr(exc, "status_code", None) in TRANSIENT_STATUS


class ClaudeGenerator:
    """Call Claude Haiku and parse a cited answer. Never logs the API key."""

    def __init__(
        self,
        *,
        client: Any = None,
        model: str = DEFAULT_MODEL,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if client is None:
            client = anthropic.Anthropic(max_retries=2)
        self._client = client
        self.model = model
        self._sleep = sleeper

    @property
    def name(self) -> str:
        return self.model

    def generate(
        self, question: str, chunks: list[RetrievedChunk]
    ) -> tuple[AnswerDraft, str, int, int]:
        last_error = "no attempt"
        for attempt in range(MAX_ATTEMPTS):
            try:
                message = self._client.messages.parse(
                    model=self.model,
                    max_tokens=MAX_TOKENS,
                    system=CLAUDE_SYSTEM,
                    messages=[{"role": "user", "content": claude_user_message(question, chunks)}],
                    output_format=AnswerDraft,
                )
            except anthropic.AuthenticationError:
                raise AuthenticationFailed(
                    "Anthropic rejected the API key. The key was not recorded."
                ) from None
            except Exception as exc:
                last_error = public_error(exc)
                if is_transient(exc) and attempt < MAX_ATTEMPTS - 1:
                    self._sleep(2**attempt)
                    continue
                raise RuntimeError(last_error) from None
            return _from_message(message)
        raise RuntimeError(last_error)


def _token_counts(message: Any) -> tuple[int, int]:
    usage = getattr(message, "usage", None)
    return (
        int(getattr(usage, "input_tokens", 0) or 0),
        int(getattr(usage, "output_tokens", 0) or 0),
    )


def _from_message(message: Any) -> tuple[AnswerDraft, str, int, int]:
    input_tokens, output_tokens = _token_counts(message)
    if getattr(message, "stop_reason", None) == "refusal":
        raise RuntimeError("refusal")
    parsed = getattr(message, "parsed_output", None)
    if parsed is None:
        reason = getattr(message, "stop_reason", None) or "empty"
        raise RuntimeError(f"no output ({reason})")
    try:
        draft = parsed if isinstance(parsed, AnswerDraft) else AnswerDraft.model_validate(parsed)
    except (ValidationError, TypeError, ValueError) as exc:
        raise RuntimeError(public_error(exc)) from None
    raw = draft.model_dump_json()
    return draft, raw, input_tokens, output_tokens
