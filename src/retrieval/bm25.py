"""BM25 retriever using rank_bm25 (CPU-only, base dep)."""

from __future__ import annotations

import re

from src.data.schema import Chunk, Doc

from .base import Retriever

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _tokenize(s: str) -> list[str]:
    """Whitespace + char-bigrams for CJK fallback. No external tokenizer required."""
    words = _TOKEN_RE.findall(s.lower())
    bigrams = [s[i : i + 2] for i in range(len(s) - 1) if not s[i].isspace()]
    return words + bigrams


class BM25Retriever(Retriever):
    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._bm25 = None  # lazy import; type: ignore[assignment]

    def index(self, docs: list[Doc]) -> None:
        from rank_bm25 import BM25Okapi

        self._chunks = self._flatten(docs)
        corpus = [_tokenize(c.text) for c in self._chunks]
        # rank_bm25 fails on empty corpus — guard.
        if not corpus:
            self._bm25 = None
            return
        self._bm25 = BM25Okapi(corpus)

    def retrieve(self, query: str, k: int = 10) -> list[Chunk]:
        if self._bm25 is None or not self._chunks:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        idx = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [self._chunks[i] for i in idx]
