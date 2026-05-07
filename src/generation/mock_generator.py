"""Mock generator: emit official LongBench-Cite-style raw text.

Output uses the same `<statement>...<cite>[s-e]</cite></statement>` markers
that the real LongCite SFT model produces, so downstream `postprocess()` works
identically regardless of backend.

Sentence indices `[s-e]` reference sentences in the full *context* (not chunks),
matching the official scheme. The mock cites `[0-0]` and small ranges; tests
pass a context with at least 2 sentences.
"""

from __future__ import annotations

from src.data.schema import Chunk

from .base import Generator


class MockGenerator(Generator):
    """Emit a tiny multi-statement answer with official-format cite markers."""

    def __init__(self, snippet_len: int = 40, max_chunks: int = 3) -> None:
        self.snippet_len = snippet_len
        self.max_chunks = max_chunks

    def generate(self, question: str, chunks: list[Chunk]) -> str:
        if not chunks:
            return f"<statement>关于 {question}：未检索到相关材料。</statement>"
        parts: list[str] = []
        for i, c in enumerate(chunks[: self.max_chunks]):
            snippet = c.text.strip().replace("\n", " ")[: self.snippet_len]
            parts.append(
                f"<statement>{snippet}<cite>[{i}-{i}]</cite></statement>"
            )
        return "".join(parts)
