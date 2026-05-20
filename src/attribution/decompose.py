"""Atomic-fact decomposition.

Mock-First: `MockDecomposer` is a pure-rule splitter that runs without any
network. `LLMDecomposer` calls DeepSeek-V3 (OpenAI-compatible endpoint) and
is gated by `pytest.mark.api` in tests.
"""

from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod

from src.data.schema import AtomicFact

# Chinese + English sentence delimiters
_SENT_SPLIT = re.compile(r"(?<=[。！？!?])|(?<=;)|(?<=；)")
# Intra-sentence connectives that often introduce a new atomic fact
_CONJ_SPLIT = re.compile(r"(?<=并且)|(?<=然后)|(?<=而且)|(?<=同时)|(?<=另外)|(?<=以及)")
_MIN_LEN = 5


class Decomposer(ABC):
    """Decompose an answer string into atomic facts."""

    @abstractmethod
    def decompose(self, answer: str) -> list[AtomicFact]: ...


class MockDecomposer(Decomposer):
    """Rule-based decomposer: split on sentence + connective boundaries."""

    def decompose(self, answer: str) -> list[AtomicFact]:
        if not answer or not answer.strip():
            return []
        atoms: list[AtomicFact] = []
        sent_idx = 0
        for sent in _SENT_SPLIT.split(answer):
            sent = sent.strip()
            if not sent:
                continue
            for piece in _CONJ_SPLIT.split(sent):
                piece = piece.strip(" ，,。.；;\t")
                if len(piece) < _MIN_LEN:
                    continue
                atoms.append(
                    AtomicFact(
                        atom_id=f"a{len(atoms)}",
                        text=piece,
                        source_sentence_idx=sent_idx,
                    )
                )
            sent_idx += 1
        return atoms


# ---------------------------------------------------------------------------
# LLM-backed implementation
# ---------------------------------------------------------------------------

DECOMPOSE_PROMPT = """You are an atomic-fact decomposer. Split the answer below
into indivisible atomic facts, one per line. Strip subjective evaluations and
connective words. Output only the atomic facts, no numbering, no bullets.

CRITICAL LANGUAGE RULE: The atomic facts MUST be in the SAME LANGUAGE as the
answer. If the answer is English, every atom must be English. If the answer is
Chinese, every atom must be Chinese. Do NOT translate.

Answer:
{answer}
"""


class LLMDecomposer(Decomposer):
    """DeepSeek-V3 backed decomposer.

    Uses OpenAI-compatible client. Requires env var `DEEPSEEK_API_KEY`.
    """

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        env_key: str = "DEEPSEEK_API_KEY",
        timeout: float = 30.0,
    ):
        self.base_url = (
            base_url
            or os.environ.get("YUNWU_BASE_URL")
            or "https://api.deepseek.com"
        )
        self.model = (
            model
            or os.environ.get("DECOMPOSE_MODEL")
            or "deepseek-chat"
        )
        self.env_key = env_key
        self.timeout = timeout

    def decompose(self, answer: str) -> list[AtomicFact]:
        from openai import OpenAI  # local import to keep mock path import-light

        from src.telemetry.token_tracker import get_tracker

        api_key = os.environ.get("YUNWU_API_KEY") or os.environ.get(self.env_key)
        if not api_key:
            raise RuntimeError(
                f"Neither YUNWU_API_KEY nor {self.env_key} is set; "
                "LLMDecomposer requires an API key."
            )
        client = OpenAI(api_key=api_key, base_url=self.base_url, timeout=self.timeout)
        resp = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": DECOMPOSE_PROMPT.format(answer=answer)}],
            temperature=0.0,
        )
        get_tracker().record_response(self.model, resp)
        text = resp.choices[0].message.content or ""
        atoms: list[AtomicFact] = []
        for i, line in enumerate(text.splitlines()):
            line = line.strip(" -·•\t")
            if len(line) < _MIN_LEN:
                continue
            atoms.append(AtomicFact(atom_id=f"a{i}", text=line))
        return atoms
