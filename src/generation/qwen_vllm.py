"""S-track stub: Qwen2.5-7B-AWQ via vLLM. Server-only.

The class signature is kept import-safe so tests can introspect; instantiation
raises until the server is provisioned (see Phase S1).
"""

from __future__ import annotations

from src.data.schema import Chunk

from .base import Generator


# TODO(server): real vLLM-backed implementation; load AWQ checkpoint, register
# KV cache, expose hidden states for the JSD signal. See Phase S1 in TODO.md.
class QwenVLLMGenerator(Generator):
    def __init__(self, model_path: str = "Qwen/Qwen2.5-7B-Instruct-AWQ", **kwargs) -> None:
        raise NotImplementedError(
            "QwenVLLMGenerator is server-only; not available in Phase L. See Phase S1."
        )

    def generate(self, question: str, chunks: list[Chunk]) -> str:  # pragma: no cover
        raise NotImplementedError
