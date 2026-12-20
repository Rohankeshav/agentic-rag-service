"""HotpotQA download, typed loader, chunking, and gold-passage coverage check."""

from agentic_rag.corpus.chunking import chunk_documents
from agentic_rag.corpus.gold_check import check_gold_passages
from agentic_rag.corpus.loader import (
    build_corpus,
    load_questions,
    load_questions_with_report,
)

__all__ = [
    "build_corpus",
    "check_gold_passages",
    "chunk_documents",
    "load_questions",
    "load_questions_with_report",
]
