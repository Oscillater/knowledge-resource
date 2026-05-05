"""Dense retriever — BGE-small-zh-v1.5 cosine. CPU-friendly, lazy-loaded.

Requires the `cpu-models` extra (`uv sync --extra cpu-models`).
"""

from __future__ import annotations

import numpy as np

from src.data.schema import Chunk, Doc

from .base import Retriever


class BGERetriever(Retriever):
    MODEL_NAME = "BAAI/bge-small-zh-v1.5"

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or self.MODEL_NAME
        self._model = None
        self._chunks: list[Chunk] = []
        self._embs: np.ndarray | None = None

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "BGERetriever requires the `cpu-models` extra. "
                "Run:  uv sync --extra cpu-models"
            ) from e
        self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def index(self, docs: list[Doc]) -> None:
        self._chunks = self._flatten(docs)
        if not self._chunks:
            self._embs = None
            return
        m = self._load()
        self._embs = m.encode(
            [c.text for c in self._chunks], normalize_embeddings=True
        ).astype(np.float32)

    def retrieve(self, query: str, k: int = 10) -> list[Chunk]:
        if self._embs is None or not self._chunks:
            return []
        m = self._load()
        q = m.encode([query], normalize_embeddings=True).astype(np.float32)
        sims = (self._embs @ q.T).squeeze(-1)
        idx = np.argsort(-sims)[:k]
        return [self._chunks[int(i)] for i in idx]
