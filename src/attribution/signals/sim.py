"""Similarity signal — Mock (Jaccard) + real (BGE-small-zh)."""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np

from .base import SignalScorer

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _tokens(s: str) -> set[str]:
    # mix character n-grams (for CJK) + ascii words
    words = set(_TOKEN_RE.findall(s.lower()))
    chars = {s[i : i + 2] for i in range(len(s) - 1) if not s[i].isspace()}
    return words | chars


class MockSim(SignalScorer):
    """Token + bigram Jaccard. Pure-CPU, no model load."""

    def score(self, atom: str, chunk: str) -> float:
        a, c = _tokens(atom), _tokens(chunk)
        if not a or not c:
            return 0.0
        return len(a & c) / len(a | c)


class BGESim(SignalScorer):
    """BGE-small-zh-v1.5 cosine similarity (CPU). Lazy-loaded."""

    MODEL_NAME = "BAAI/bge-small-zh-v1.5"

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or self.MODEL_NAME
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "BGESim requires the `cpu-models` extra. Run:  uv sync --extra cpu-models"
            ) from e
        self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def score(self, atom: str, chunk: str) -> float:
        m = self._load()
        emb = m.encode([atom, chunk], normalize_embeddings=True)
        return float(np.dot(emb[0], emb[1]))

    def score_batch(self, atoms: Sequence[str], chunks: Sequence[str]) -> np.ndarray:
        m = self._load()
        ea = m.encode(list(atoms), normalize_embeddings=True)
        ec = m.encode(list(chunks), normalize_embeddings=True)
        return (ea @ ec.T).astype(np.float32)


class BM25Sim(SignalScorer):
    """BM25 over candidate chunks. score(atom, chunk) is meaningless out of
    context — BM25 needs the full candidate corpus to compute IDF — so use
    `score_batch(queries, candidates)` which indexes the candidates first."""

    def score(self, atom: str, chunk: str) -> float:
        # Degenerate single-chunk case: corpus = [chunk]; score == query×chunk
        return float(self.score_batch([atom], [chunk])[0, 0])

    def score_batch(self, atoms: Sequence[str], chunks: Sequence[str]) -> np.ndarray:
        from rank_bm25 import BM25Okapi

        from src.retrieval.bm25 import _tokenize as _bm25_tok

        corpus = [_bm25_tok(c) for c in chunks]
        if not corpus:
            return np.zeros((len(atoms), 0), dtype=np.float32)
        bm25 = BM25Okapi(corpus)
        out = np.zeros((len(atoms), len(chunks)), dtype=np.float32)
        for i, a in enumerate(atoms):
            scores = bm25.get_scores(_bm25_tok(a))
            out[i] = scores.astype(np.float32)
        # Normalise rows to [0, 1] for fusion compatibility (BM25 is unbounded)
        row_max = out.max(axis=1, keepdims=True)
        row_max[row_max == 0] = 1.0  # avoid divide-by-zero
        return out / row_max
