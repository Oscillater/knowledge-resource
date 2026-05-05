"""Mock generator: template + injected pseudo-citations.

Output schema matches what a real LLM would produce — inline `[chunk_id]`
markers — so downstream attribution code is identical regardless of backend.
"""

from __future__ import annotations

from src.data.schema import Chunk

from .base import Generator


class MockGenerator(Generator):
    """Concatenate first N chars of each chunk + inject `[chunk_id]` markers."""

    def __init__(self, snippet_len: int = 40, max_chunks: int = 5) -> None:
        self.snippet_len = snippet_len
        self.max_chunks = max_chunks

    def generate(self, question: str, chunks: list[Chunk]) -> str:
        if not chunks:
            return f"关于 {question}：未检索到相关材料。"
        parts = [f"关于 {question}："]
        for c in chunks[: self.max_chunks]:
            snippet = c.text.strip().replace("\n", " ")[: self.snippet_len]
            parts.append(f"{snippet}[{c.chunk_id}]。")
        return "".join(parts)
