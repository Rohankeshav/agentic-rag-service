"""Download/unpack path tested without network access."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from agentic_rag.corpus.download import HF_REVISION, parquet_url, parquet_urls, unpack_split
from agentic_rag.corpus.loader import load_questions


def test_download_url_is_pinned_to_a_commit() -> None:
    url = parquet_url("validation")
    assert HF_REVISION in url
    assert "/resolve/main/" not in url
    assert "distractor/validation" in url
    train_urls = parquet_urls("train")
    assert len(train_urls) == 2
    assert all(HF_REVISION in item for item in train_urls)


def test_unpack_split_round_trip(tmp_path: Path) -> None:
    table = pa.table(
        {
            "id": ["ex-1"],
            "question": ["Who wrote COBOL?"],
            "answer": ["Grace Hopper"],
            "type": ["bridge"],
            "level": ["easy"],
            "supporting_facts": [
                {"title": ["Grace Hopper"], "sent_id": [0]},
            ],
            "context": [
                {
                    "title": ["Grace Hopper", "COBOL"],
                    "sentences": [
                        ["Grace Hopper was an American computer scientist."],
                        ["COBOL is a business programming language."],
                    ],
                }
            ],
        }
    )
    parquet_path = tmp_path / "raw" / "validation.parquet"
    parquet_path.parent.mkdir(parents=True)
    pq.write_table(table, parquet_path)

    count = unpack_split(parquet_path, tmp_path / "validation", "validation")
    assert count == 1

    questions_path = tmp_path / "validation" / "questions.jsonl"
    row = json.loads(questions_path.read_text(encoding="utf-8").strip())
    assert row["id"] == "ex-1"
    assert row["supporting_facts"]["sent_id"] == [0]

    loaded = load_questions("validation", tmp_path)
    assert len(loaded) == 1
    assert loaded[0].gold_passages[0].text.startswith("Grace Hopper")
