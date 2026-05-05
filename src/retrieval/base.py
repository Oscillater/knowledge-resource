"""Retriever abstract base."""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.data.schema import Chunk, Doc


class Retriever(ABC):
    """Index a set of docs, then retrieve top-k chunks for a query."""

    @abstractmethod
    def index(self, docs: list[Doc]) -> None: ...

    @abstractmethod
    def retrieve(self, query: str, k: int = 10) -> list[Chunk]: ...

    @staticmethod
    def _flatten(docs: list[Doc]) -> list[Chunk]:
        """Collect all chunks from a list of docs (preserving order)."""
        out: list[Chunk] = []
        for d in docs:
            out.extend(d.chunks)
        return out
