"""One logged step in an agent run."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class TraceStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step: int = Field(ge=1)
    tool: str
    arguments: dict
    ok: bool
    result_preview: str
    elapsed_ms: float
    error: str | None = None
