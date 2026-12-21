"""Load unpacked HotpotQA into typed Document and Question objects.

The on-disk layout (written by `download.py`) is:

    data/hotpotqa/
      meta.json
      LICENSE.txt
      raw/<split>.parquet
      <split>/questions.jsonl

Questions keep their per-example context. The shared corpus is built by
deduplicating Wikipedia paragraphs by title, preferring supporting-fact texts
so gold sentences always match the indexed document.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from agentic_rag.corpus.download import DEFAULT_DATA_DIR, QUESTIONS_FILE, Split
from agentic_rag.models import Document, GoldPassage, Question

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def title_to_doc_id(title: str) -> str:
    """Stable, filesystem-safe id derived from the Wikipedia title."""
    slug = _SLUG_RE.sub("_", title.lower()).strip("_")
    return slug or "untitled"


def _read_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_no}: {exc}") from exc


def iter_raw_questions(split: Split, data_dir: Path = DEFAULT_DATA_DIR) -> Iterator[dict]:
    """Yield raw question dicts for one unpacked split."""
    path = data_dir / split / QUESTIONS_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"missing {path}. Run: uv run agentic-rag-download-hotpot --splits {split}"
        )
    yield from _read_jsonl(path)


def build_corpus(
    splits: tuple[Split, ...] = ("validation",),
    data_dir: Path = DEFAULT_DATA_DIR,
    question_ids: set[str] | None = None,
) -> list[Document]:
    """Build the shared document corpus from the requested splits.

    Supporting-fact paragraphs are recorded first so their sentence lists win
    over any conflicting distractor variant of the same title (rare; observed
    only among distractors on the official validation split).
    """
    supporting: dict[str, tuple[list[str], str]] = {}
    distractors: dict[str, tuple[list[str], str]] = {}

    for split in splits:
        for raw in iter_raw_questions(split, data_dir):
            if question_ids is not None and raw["id"] not in question_ids:
                continue
            titles = raw["context"]["title"]
            sentences_list = raw["context"]["sentences"]
            ctx = {t: list(s) for t, s in zip(titles, sentences_list, strict=True)}
            for title in raw["supporting_facts"]["title"]:
                if title not in supporting:
                    supporting[title] = (ctx[title], split)
            for title, sents in ctx.items():
                if title not in supporting and title not in distractors:
                    distractors[title] = (sents, split)

    # Supporting texts always win over distractor variants of the same title.
    merged: dict[str, tuple[list[str], str]] = dict(distractors)
    merged.update(supporting)

    documents: list[Document] = []
    seen_ids: dict[str, str] = {}
    for title, (sents, split) in sorted(merged.items(), key=lambda item: item[0].lower()):
        doc_id = title_to_doc_id(title)
        if doc_id in seen_ids and seen_ids[doc_id] != title:
            # Extremely rare slug collision: disambiguate with a numeric suffix.
            suffix = 2
            while f"{doc_id}_{suffix}" in seen_ids:
                suffix += 1
            doc_id = f"{doc_id}_{suffix}"
        seen_ids[doc_id] = title
        documents.append(
            Document.from_sentences(
                doc_id=doc_id,
                title=title,
                sentences=sents,
                source_split=split,
            )
        )
    return documents


@dataclass(frozen=True)
class SkippedGoldFact:
    """A HotpotQA supporting fact that cannot be resolved against its context."""

    question_id: str
    title: str
    sent_id: int
    reason: str


@dataclass(frozen=True)
class LoadResult:
    questions: list[Question]
    skipped_gold: tuple[SkippedGoldFact, ...]


def load_questions(
    split: Split = "validation",
    data_dir: Path = DEFAULT_DATA_DIR,
    documents: list[Document] | None = None,
    *,
    strict: bool = False,
) -> list[Question]:
    """Load typed questions with gold passages resolved to corpus doc ids.

    By default, supporting facts that point at a missing title or an out-of-range
    sentence index are skipped and counted (see `load_questions_with_report`).
    Pass `strict=True` to raise instead — useful in unit tests with clean fixtures.
    """
    return load_questions_with_report(split, data_dir, documents=documents, strict=strict).questions


def load_questions_with_report(
    split: Split = "validation",
    data_dir: Path = DEFAULT_DATA_DIR,
    documents: list[Document] | None = None,
    *,
    strict: bool = False,
) -> LoadResult:
    """Like `load_questions`, but also returns skipped supporting facts."""
    if documents is None:
        documents = build_corpus((split,), data_dir)
    title_to_doc = {doc.title: doc for doc in documents}

    questions: list[Question] = []
    skipped: list[SkippedGoldFact] = []
    for raw in iter_raw_questions(split, data_dir):
        titles = raw["context"]["title"]
        sentences_list = raw["context"]["sentences"]
        ctx = {t: list(s) for t, s in zip(titles, sentences_list, strict=True)}

        gold: list[GoldPassage] = []
        fact_titles = raw["supporting_facts"]["title"]
        fact_sent_ids = raw["supporting_facts"]["sent_id"]
        for title, sent_id in zip(fact_titles, fact_sent_ids, strict=True):
            sent_id_int = int(sent_id)
            if title not in ctx:
                fact = SkippedGoldFact(
                    question_id=raw["id"],
                    title=title,
                    sent_id=sent_id_int,
                    reason="supporting title missing from context",
                )
                if strict:
                    raise KeyError(f"question {fact.question_id}: {fact.reason}: {title!r}")
                skipped.append(fact)
                continue
            sents = ctx[title]
            if sent_id_int < 0 or sent_id_int >= len(sents):
                fact = SkippedGoldFact(
                    question_id=raw["id"],
                    title=title,
                    sent_id=sent_id_int,
                    reason=(f"sent_id out of range for title (len={len(sents)})"),
                )
                if strict:
                    raise IndexError(
                        f"question {fact.question_id}: {fact.reason}: "
                        f"title={title!r} sent_id={sent_id_int}"
                    )
                skipped.append(fact)
                continue
            doc = title_to_doc.get(title)
            if doc is None:
                fact = SkippedGoldFact(
                    question_id=raw["id"],
                    title=title,
                    sent_id=sent_id_int,
                    reason="supporting title missing from corpus",
                )
                if strict:
                    raise KeyError(f"question {fact.question_id}: {fact.reason}: {title!r}")
                skipped.append(fact)
                continue
            gold.append(
                GoldPassage(
                    title=title,
                    sent_id=sent_id_int,
                    doc_id=doc.id,
                    text=sents[sent_id_int],
                )
            )

        questions.append(
            Question(
                id=raw["id"],
                question=raw["question"],
                answer=raw["answer"],
                type=raw["type"],
                level=raw["level"],
                split=raw.get("split", split),
                gold_passages=tuple(gold),
            )
        )
    return LoadResult(questions=questions, skipped_gold=tuple(skipped))
