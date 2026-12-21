"""Fixed evaluation splits.

HotpotQA distractor has no public labelled test set. We therefore:

- use the official **validation** split as the held-out **test** set
- carve a **dev** set from **train** by taking the first `DEV_SIZE` ids after
  sorting ids as strings (no random seed)

The searchable corpus for a split is the set of Wikipedia paragraphs that
appear in that split's selected questions. Dev therefore searches a few
thousand paragraphs, not the entire train dump.

Never tune on the test split.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from agentic_rag.corpus.download import DEFAULT_DATA_DIR, QUESTIONS_FILE
from agentic_rag.corpus.loader import build_corpus, load_questions
from agentic_rag.models import Document, Question

EvalSplit = Literal["dev", "test"]
DEV_SIZE = 500


def _train_ids_sorted(data_dir: Path) -> list[str]:
    path = data_dir / "train" / QUESTIONS_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"missing {path}. Run: uv run agentic-rag-download-hotpot --splits train"
        )
    ids = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                ids.append(json.loads(line)["id"])
    return sorted(ids)


def eval_questions(
    split: EvalSplit,
    data_dir: Path = DEFAULT_DATA_DIR,
    *,
    limit: int | None = None,
) -> tuple[list[Question], list[Document]]:
    """Return (questions, corpus documents) for a named eval split."""
    if split == "test":
        documents = build_corpus(("validation",), data_dir)
        questions = load_questions("validation", data_dir, documents=documents)
    elif split == "dev":
        chosen = set(_train_ids_sorted(data_dir)[:DEV_SIZE])
        documents = build_corpus(("train",), data_dir, question_ids=chosen)
        questions = load_questions("train", data_dir, documents=documents)
        questions = [q for q in questions if q.id in chosen]
        questions = sorted(questions, key=lambda q: q.id)
    else:
        raise ValueError(f"unknown eval split: {split!r}")

    if limit is not None:
        questions = questions[:limit]
    return questions, documents
