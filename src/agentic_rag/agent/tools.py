"""Tools the agent may call: corpus search, document lookup, calculator.

The calculator parses an arithmetic expression with `ast`. It does not call
`eval`, so a tool argument cannot run Python.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Callable

from agentic_rag.corpus.loader import title_to_doc_id
from agentic_rag.generation.schema import RetrievedChunk
from agentic_rag.models import Chunk, Document
from agentic_rag.retrieval.embed import Embedder
from agentic_rag.retrieval.search import DenseIndex

_BINOPS: dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_UNARY: dict[type, Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class ToolError(ValueError):
    """The tool rejected its arguments. The agent sees the message."""


def calculate(expression: str) -> str:
    """Evaluate a numeric expression with +, -, *, /, and parentheses."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"invalid expression: {expression}") from exc
    value = _eval_node(tree.body)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Div) and right == 0:
            raise ToolError("division by zero")
        return _BINOPS[type(node.op)](left, right)
    raise ToolError("only numbers and + - * / are allowed")


class CorpusTools:
    """Search and lookup over one eval split's chunks and documents."""

    def __init__(
        self,
        *,
        dense: DenseIndex,
        embedder: Embedder,
        chunks: list[Chunk],
        documents: list[Document],
    ) -> None:
        self.dense = dense
        self.embedder = embedder
        self.chunks_by_doc: dict[str, list[Chunk]] = {}
        for chunk in chunks:
            self.chunks_by_doc.setdefault(chunk.doc_id, []).append(chunk)
        self.documents = {doc.id: doc for doc in documents}
        self.seen: dict[str, RetrievedChunk] = {}

    def search_corpus(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        if not query.strip():
            raise ToolError("query is empty")
        if k < 1 or k > 10:
            raise ToolError("k must be between 1 and 10")
        vector = self.embedder.embed([query])[0]
        hits = self.dense.search(vector, k)
        retrieved = [
            RetrievedChunk(chunk_id=chunk.id, text=chunk.text, score=score) for chunk, score in hits
        ]
        for item in retrieved:
            self.seen[item.chunk_id] = item
        return retrieved

    def get_document(self, doc_id_or_title: str) -> list[RetrievedChunk]:
        key = doc_id_or_title.strip()
        if not key:
            raise ToolError("document id is empty")
        doc_id = key if key in self.chunks_by_doc else title_to_doc_id(key)
        chunks = self.chunks_by_doc.get(doc_id)
        if not chunks:
            raise ToolError(f"unknown document: {doc_id_or_title}")
        retrieved = [
            RetrievedChunk(chunk_id=chunk.id, text=chunk.text, score=1.0) for chunk in chunks
        ]
        for item in retrieved:
            self.seen[item.chunk_id] = item
        return retrieved

    def calculator(self, expression: str) -> str:
        return calculate(expression)

    def reset(self) -> None:
        self.seen.clear()
