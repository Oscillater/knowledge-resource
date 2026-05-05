"""BGE-Reranker-base cross-encoder. Lazy-loaded.

Requires the `cpu-models` extra.
"""

from __future__ import annotations

from src.data.schema import Chunk


class BGEReranker:
    MODEL_NAME = "BAAI/bge-reranker-base"

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or self.MODEL_NAME
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "BGEReranker requires the `cpu-models` extra. "
                "Run:  uv sync --extra cpu-models"
            ) from e
        self._model = CrossEncoder(self.model_name, device="cpu")
        return self._model

    def rerank(self, query: str, chunks: list[Chunk], top_n: int = 10) -> list[Chunk]:
        if not chunks:
            return []
        m = self._load()
        pairs = [(query, c.text) for c in chunks]
        scores = m.predict(pairs)
        order = sorted(range(len(chunks)), key=lambda i: -float(scores[i]))
        return [chunks[i] for i in order[:top_n]]
