"""Build chunk embeddings, a dense index, a BM25 index, and the pgvector table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from agentic_rag.corpus.chunking import DEFAULT_MAX_CHARS, chunk_documents
from agentic_rag.corpus.download import DEFAULT_DATA_DIR
from agentic_rag.eval.splits import EvalSplit, eval_questions
from agentic_rag.models import Chunk
from agentic_rag.retrieval.embed import MiniLMEmbedder
from agentic_rag.retrieval.pg import connect, init_schema, replace_chunks
from agentic_rag.retrieval.search import Bm25Index, DenseIndex, embed_chunks

DEFAULT_INDEX_DIR = Path("data/index")


def cache_paths(index_dir: Path, split: EvalSplit, model_name: str) -> tuple[Path, Path]:
    safe = model_name.replace("/", "__")
    return (
        index_dir / f"{split}-{safe}-chunks.json",
        index_dir / f"{split}-{safe}-embeddings.npy",
    )


def save_index(
    index_dir: Path,
    split: EvalSplit,
    model_name: str,
    chunks: list[Chunk],
    embeddings: np.ndarray,
) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    chunks_path, emb_path = cache_paths(index_dir, split, model_name)
    payload = [chunk.model_dump() for chunk in chunks]
    chunks_path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    np.save(emb_path, embeddings)


def load_index(
    index_dir: Path, split: EvalSplit, model_name: str
) -> tuple[list[Chunk], np.ndarray]:
    chunks_path, emb_path = cache_paths(index_dir, split, model_name)
    if not chunks_path.exists() or not emb_path.exists():
        raise FileNotFoundError(
            f"missing index for {split}. Run: uv run agentic-rag-build-index --split {split}"
        )
    raw = json.loads(chunks_path.read_text(encoding="utf-8"))
    chunks = [Chunk.model_validate(item) for item in raw]
    embeddings = np.load(emb_path)
    return chunks, embeddings


def build_split_index(
    split: EvalSplit,
    data_dir: Path = DEFAULT_DATA_DIR,
    index_dir: Path = DEFAULT_INDEX_DIR,
    max_chars: int = DEFAULT_MAX_CHARS,
    *,
    write_pgvector: bool = True,
) -> tuple[list[Chunk], np.ndarray]:
    questions, documents = eval_questions(split, data_dir)
    del questions  # corpus comes from the split's documents
    chunks = chunk_documents(documents, max_chars=max_chars)
    embedder = MiniLMEmbedder()
    embeddings = embed_chunks(embedder, chunks)
    save_index(index_dir, split, embedder.name, chunks, embeddings)
    if write_pgvector:
        conn = connect()
        try:
            init_schema(conn, embedder.dim)
            replace_chunks(conn, chunks, embeddings)
        finally:
            conn.close()
    return chunks, embeddings


def load_retrievers(
    split: EvalSplit,
    index_dir: Path = DEFAULT_INDEX_DIR,
    model_name: str | None = None,
) -> tuple[DenseIndex, Bm25Index, list[Chunk]]:
    from agentic_rag.retrieval.embed import MINILM_MODEL_NAME

    name = model_name or MINILM_MODEL_NAME
    chunks, embeddings = load_index(index_dir, split, name)
    return DenseIndex(chunks, embeddings), Bm25Index(chunks), chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed chunks and write the retrieval index.")
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    parser.add_argument("--skip-pgvector", action="store_true")
    args = parser.parse_args()
    chunks, embeddings = build_split_index(
        args.split,
        data_dir=args.data_dir,
        index_dir=args.index_dir,
        max_chars=args.max_chars,
        write_pgvector=not args.skip_pgvector,
    )
    print(
        f"split={args.split} chunks={len(chunks)} dim={embeddings.shape[1]} "
        f"index_dir={args.index_dir}"
    )


if __name__ == "__main__":
    main()
