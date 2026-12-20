"""Check that every cited chunk id was actually retrieved.

The model is not trusted to stay inside the retrieved set. A citation that
names any other id fails the check. An answer that is not an abstention must
cite at least one retrieved chunk.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CitationCheck:
    ok: bool
    accepted_ids: list[str]
    invalid_ids: list[str]


def check_citations(
    cited_ids: list[str],
    retrieved_ids: list[str],
    *,
    abstained: bool,
) -> CitationCheck:
    retrieved = set(retrieved_ids)
    # Preserve order, drop duplicates.
    seen: set[str] = set()
    ordered: list[str] = []
    for chunk_id in cited_ids:
        if chunk_id not in seen:
            seen.add(chunk_id)
            ordered.append(chunk_id)

    invalid = [chunk_id for chunk_id in ordered if chunk_id not in retrieved]
    accepted = [chunk_id for chunk_id in ordered if chunk_id in retrieved]

    if abstained:
        # An abstention should not cite sources. Extra ids are a failed check.
        return CitationCheck(ok=not ordered, accepted_ids=[], invalid_ids=ordered)

    ok = bool(accepted) and not invalid
    return CitationCheck(ok=ok, accepted_ids=accepted, invalid_ids=invalid)
