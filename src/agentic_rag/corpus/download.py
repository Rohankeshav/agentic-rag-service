"""Download HotpotQA (distractor) from Hugging Face and unpack it for the loader.

Source: https://huggingface.co/datasets/hotpotqa/hotpot_qa (CC-BY-SA-4.0).
HotpotQA is a multi-hop Wikipedia QA set with sentence-level supporting facts.
That gives us gold passages for retrieval eval (M2), gold answers for answer
scoring (M3), and multi-hop questions for comparing single-shot RAG vs an agent
(M4).

Usage:
    uv run agentic-rag-download-hotpot [--data-dir data/hotpotqa] [--splits validation]
"""

from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
from pathlib import Path
from typing import Literal

import pyarrow.parquet as pq

Split = Literal["train", "validation"]
SPLITS: tuple[Split, ...] = ("train", "validation")

HF_REPO = "hotpotqa/hotpot_qa"
# Pin a commit so everyone downloads byte-identical data, even if the repo changes later.
HF_REVISION = "1908d6afbbead072334abe2965f91bd2709910ab"
HF_CONFIG = "distractor"
DATASET_LICENSE = "CC-BY-SA-4.0"
DATASET_URL = f"https://huggingface.co/datasets/{HF_REPO}"

DEFAULT_DATA_DIR = Path("data/hotpotqa")
QUESTIONS_FILE = "questions.jsonl"


def parquet_urls(split: Split) -> tuple[str, ...]:
    """Return the pinned Hugging Face resolve URLs for one distractor split."""
    if split == "validation":
        filenames = ("distractor/validation-00000-of-00001.parquet",)
    elif split == "train":
        filenames = (
            "distractor/train-00000-of-00002.parquet",
            "distractor/train-00001-of-00002.parquet",
        )
    else:
        raise ValueError(f"unknown split: {split!r}")
    return tuple(
        f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}/{name}"
        for name in filenames
    )


def parquet_url(split: Split) -> str:
    """First (or only) Parquet URL for a split. Prefer `parquet_urls` for train."""
    return parquet_urls(split)[0]


def download_file(url: str, destination: Path) -> None:
    """Stream `url` to `destination`, writing to a temp file first so an interrupted
    download never leaves a truncated file that looks complete."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as out:
        shutil.copyfileobj(response, out)
    partial.rename(destination)


def _row_to_question(row: dict, split: Split) -> dict:
    """Convert one Parquet row into a JSON-serializable question record."""
    context_titles = list(row["context"]["title"])
    context_sentences = [list(sents) for sents in row["context"]["sentences"]]
    return {
        "id": row["id"],
        "question": row["question"],
        "answer": row["answer"],
        "type": row["type"],
        "level": row["level"],
        "split": split,
        "supporting_facts": {
            "title": list(row["supporting_facts"]["title"]),
            "sent_id": [int(x) for x in row["supporting_facts"]["sent_id"]],
        },
        "context": {
            "title": context_titles,
            "sentences": context_sentences,
        },
    }


def unpack_split(parquet_path: Path, split_dir: Path, split: Split) -> int:
    """Write questions.jsonl for one Parquet file. Returns the number of records."""
    return unpack_parquets((parquet_path,), split_dir, split)


def unpack_parquets(
    parquet_paths: tuple[Path, ...] | list[Path], split_dir: Path, split: Split
) -> int:
    """Write questions.jsonl from one or more Parquet shards. Returns the record count."""
    split_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    out_path = split_dir / QUESTIONS_FILE
    with out_path.open("w", encoding="utf-8") as out:
        for parquet_path in parquet_paths:
            for batch in pq.ParquetFile(parquet_path).iter_batches(batch_size=128):
                for row in batch.to_pylist():
                    out.write(json.dumps(_row_to_question(row, split), ensure_ascii=False) + "\n")
                    count += 1
    return count


def write_meta(data_dir: Path, counts: dict[str, int]) -> None:
    """Record the pinned revision, license, and per-split counts next to the data."""
    meta = {
        "dataset": HF_REPO,
        "config": HF_CONFIG,
        "revision": HF_REVISION,
        "license": DATASET_LICENSE,
        "url": DATASET_URL,
        "splits": counts,
        "notes": (
            "Train downloads both official distractor shards. "
            "Validation is the full official distractor validation split."
        ),
    }
    (data_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (data_dir / "LICENSE.txt").write_text(
        f"HotpotQA data is licensed under {DATASET_LICENSE}.\n"
        f"Source: {DATASET_URL} (revision {HF_REVISION}).\n"
        "This repository's MIT license covers the code only, not the dataset.\n",
        encoding="utf-8",
    )


def download_hotpot(
    data_dir: Path = DEFAULT_DATA_DIR,
    splits: tuple[Split, ...] = ("validation",),
    force: bool = False,
) -> dict[str, int]:
    """Download (if needed) and unpack the requested splits. Returns {split: count}."""
    unknown = set(splits) - set(SPLITS)
    if unknown:
        raise ValueError(f"unknown splits: {sorted(unknown)}")

    counts: dict[str, int] = {}
    for split in splits:
        urls = parquet_urls(split)
        parquet_paths: list[Path] = []
        for index, url in enumerate(urls):
            suffix = "" if len(urls) == 1 else f"-{index:05d}"
            parquet_path = data_dir / "raw" / f"{split}{suffix}.parquet"
            if force or not parquet_path.exists():
                print(f"Downloading {split} from {url} ...")
                download_file(url, parquet_path)
            parquet_paths.append(parquet_path)
        counts[split] = unpack_parquets(parquet_paths, data_dir / split, split)
        print(f"{split}: {counts[split]} records -> {data_dir / split}")

    write_meta(data_dir, counts)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Download HotpotQA distractor from Hugging Face.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--splits",
        default="validation",
        help="comma-separated splits to download (default: validation). Options: train,validation",
    )
    parser.add_argument("--force", action="store_true", help="re-download even if cached")
    args = parser.parse_args()
    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())  # type: ignore[assignment]
    download_hotpot(args.data_dir, splits=splits, force=args.force)  # type: ignore[arg-type]


if __name__ == "__main__":
    main()
