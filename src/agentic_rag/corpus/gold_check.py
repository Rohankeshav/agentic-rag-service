"""Verify that every gold supporting-fact sentence is covered by the chunks.

This is the M1 integrity check: if chunking or corpus construction drops a gold
sentence, later retrieval metrics would be silently capped below 100%. Failing
loud here is better than a mysterious recall ceiling in M2.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from agentic_rag.corpus.chunking import DEFAULT_MAX_CHARS, chunk_documents
from agentic_rag.corpus.download import DEFAULT_DATA_DIR, Split
from agentic_rag.corpus.loader import (
    SkippedGoldFact,
    build_corpus,
    load_questions_with_report,
)
from agentic_rag.models import Chunk, GoldPassage, Question


@dataclass(frozen=True)
class GoldMiss:
    question_id: str
    title: str
    sent_id: int
    doc_id: str
    reason: str


@dataclass(frozen=True)
class GoldCheckResult:
    questions: int
    gold_passages: int
    documents: int
    chunks: int
    covered: int
    missing: tuple[GoldMiss, ...]
    skipped_source_facts: tuple[SkippedGoldFact, ...]
    max_chars: int

    @property
    def ok(self) -> bool:
        # Source-data anomalies are reported but do not fail the chunk coverage check;
        # only resolvable gold passages must be present in the chunks.
        return len(self.missing) == 0

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["ok"] = self.ok
        payload["coverage"] = self.covered / self.gold_passages if self.gold_passages else 1.0
        return payload


def _index_chunks_by_doc(chunks: list[Chunk]) -> dict[str, list[Chunk]]:
    by_doc: dict[str, list[Chunk]] = defaultdict(list)
    for chunk in chunks:
        by_doc[chunk.doc_id].append(chunk)
    return by_doc


def _passage_covered(passage: GoldPassage, doc_chunks: list[Chunk]) -> str | None:
    """Return None if covered, else a reason string."""
    if not doc_chunks:
        return "no chunks for document"

    # Prefer structural coverage: the sentence index falls inside a chunk span.
    for chunk in doc_chunks:
        if chunk.sentence_start <= passage.sent_id < chunk.sentence_end:
            # Also require the exact text, so a corpus overwrite cannot hide.
            if passage.text in chunk.text:
                return None
            return "sentence index in chunk but text mismatch"

    # Fallback: exact substring anywhere in the document's chunks.
    for chunk in doc_chunks:
        if passage.text in chunk.text:
            return None
    return "sentence not found in any chunk"


def check_gold_passages(
    questions: list[Question],
    chunks: list[Chunk],
    max_chars: int = DEFAULT_MAX_CHARS,
    skipped_source_facts: tuple[SkippedGoldFact, ...] = (),
) -> GoldCheckResult:
    """Check every resolvable gold passage against the chunk inventory."""
    by_doc = _index_chunks_by_doc(chunks)
    missing: list[GoldMiss] = []
    covered = 0
    total_gold = 0

    for question in questions:
        for passage in question.gold_passages:
            total_gold += 1
            reason = _passage_covered(passage, by_doc.get(passage.doc_id, []))
            if reason is None:
                covered += 1
            else:
                missing.append(
                    GoldMiss(
                        question_id=question.id,
                        title=passage.title,
                        sent_id=passage.sent_id,
                        doc_id=passage.doc_id,
                        reason=reason,
                    )
                )

    doc_ids = {chunk.doc_id for chunk in chunks}
    return GoldCheckResult(
        questions=len(questions),
        gold_passages=total_gold,
        documents=len(doc_ids),
        chunks=len(chunks),
        covered=covered,
        missing=tuple(missing),
        skipped_source_facts=skipped_source_facts,
        max_chars=max_chars,
    )


def run_check(
    data_dir: Path = DEFAULT_DATA_DIR,
    split: Split = "validation",
    max_chars: int = DEFAULT_MAX_CHARS,
) -> GoldCheckResult:
    documents = build_corpus((split,), data_dir)
    loaded = load_questions_with_report(split, data_dir, documents=documents)
    chunks = chunk_documents(documents, max_chars=max_chars)
    return check_gold_passages(
        loaded.questions,
        chunks,
        max_chars=max_chars,
        skipped_source_facts=loaded.skipped_gold,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check that every HotpotQA gold supporting sentence is in the chunks."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--split", default="validation", choices=["train", "validation"])
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    parser.add_argument(
        "--json",
        action="store_true",
        help="print the full result as JSON (including any misses)",
    )
    args = parser.parse_args()

    result = run_check(args.data_dir, split=args.split, max_chars=args.max_chars)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        coverage = result.covered / result.gold_passages if result.gold_passages else 1.0
        print(
            f"split={args.split} questions={result.questions} "
            f"documents={result.documents} chunks={result.chunks} "
            f"gold={result.gold_passages} covered={result.covered} "
            f"coverage={coverage:.4f} skipped_source_facts="
            f"{len(result.skipped_source_facts)} max_chars={result.max_chars}"
        )
        if result.skipped_source_facts:
            print(
                f"SKIPPED {len(result.skipped_source_facts)} unresolvable supporting "
                "facts from the source data (showing up to 10):"
            )
            for fact in result.skipped_source_facts[:10]:
                print(
                    f"  q={fact.question_id} title={fact.title!r} "
                    f"sent={fact.sent_id} reason={fact.reason}"
                )
        if result.missing:
            print(f"MISSING {len(result.missing)} gold passages (showing up to 10):")
            for miss in result.missing[:10]:
                print(
                    f"  q={miss.question_id} doc={miss.doc_id} "
                    f"sent={miss.sent_id} reason={miss.reason}"
                )

    if not result.ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
