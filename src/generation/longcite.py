"""S-track stub: LongCite-8B baseline. Server-only.

No public API; must be deployed locally on the server (see Phase S1).
"""

from __future__ import annotations

from src.data.schema import Chunk

from .base import Generator


# TODO(server): load LongCite-8B weights and run inference. See Phase S1.
class LongCiteGenerator(Generator):
    def __init__(self, model_path: str = "THUDM/LongCite-glm4-9b", **kwargs) -> None:
        raise NotImplementedError(
            "LongCiteGenerator is server-only; not available in Phase L. See Phase S1."
        )

    def generate(self, question: str, chunks: list[Chunk]) -> str:  # pragma: no cover
        raise NotImplementedError
