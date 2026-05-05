"""Mock retriever — returns top-k by simple substring/token overlap.

No model, no network, no torch. Used by Demo and Pipeline mock backend.
"""

from __future__ import annotations

import re

from src.data.schema import Chunk, Doc

from .base import Retriever

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _tokens(s: str) -> set[str]:
    words = set(_TOKEN_RE.findall(s.lower()))
    chars = {s[i : i + 2] for i in range(len(s) - 1) if not s[i].isspace()}
    return words | chars


class MockRetriever(Retriever):
    """Score = Jaccard(query_tokens, chunk_tokens). Tie-break by insertion order."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []

    def index(self, docs: list[Doc]) -> None:
        self._chunks = self._flatten(docs)

    def retrieve(self, query: str, k: int = 10) -> list[Chunk]:
        if not self._chunks:
            return []
        q = _tokens(query)
        scored: list[tuple[float, int, Chunk]] = []
        for i, c in enumerate(self._chunks):
            t = _tokens(c.text)
            sim = (len(q & t) / len(q | t)) if (q and t) else 0.0
            scored.append((sim, i, c))
        # Sort by descending score, ascending insertion idx
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [c for _, _, c in scored[:k]]
