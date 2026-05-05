"""Generator abstract base."""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.data.schema import Chunk


class Generator(ABC):
    """Generate an answer (with inline citations like `[doc1]`) from retrieved chunks."""

    @abstractmethod
    def generate(self, question: str, chunks: list[Chunk]) -> str: ...
