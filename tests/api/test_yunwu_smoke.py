"""Yunwu (OpenAI-compatible proxy) smoke tests.

All tests are gated by `pytest.mark.api` and require:
    YUNWU_API_KEY   — the proxy key
    YUNWU_BASE_URL  — e.g. https://yunwu.ai/v1  (confirm with the proxy docs)

Optional model overrides (each falls back to a vendor default if unset):
    QWEN_API_MODEL, DECOMPOSE_MODEL, JUDGE_MODEL

Run:
    uv run pytest -m api
"""

from __future__ import annotations

import os

import pytest

from src.attribution.decompose import LLMDecomposer
from src.attribution.signals.nli import LLMJudgeNLI
from src.data.schema import Chunk
from src.generation.qwen_api import QwenAPIGenerator

pytestmark = pytest.mark.api


def _require_env() -> None:
    if not os.environ.get("YUNWU_API_KEY"):
        pytest.skip("YUNWU_API_KEY not set")
    if not os.environ.get("YUNWU_BASE_URL"):
        pytest.skip("YUNWU_BASE_URL not set")


def test_qwen_api_generate_minimal() -> None:
    _require_env()
    gen = QwenAPIGenerator()
    chunks = [Chunk(chunk_id="c1", doc_id="d1", text="北京是中国的首都。")]
    out = gen.generate("中国的首都是哪里？", chunks)
    assert isinstance(out, str) and out.strip(), f"empty response: {out!r}"


def test_llm_decomposer_minimal() -> None:
    _require_env()
    dec = LLMDecomposer()
    atoms = dec.decompose("北京是中国的首都，并且是政治中心。")
    assert atoms, "expected at least one atom"
    assert all(a.text for a in atoms)


def test_llm_judge_nli_minimal() -> None:
    _require_env()
    judge = LLMJudgeNLI()
    score = judge.score(atom="北京是中国的首都。", chunk="北京是中国的首都。")
    assert 0.0 <= score <= 1.0
    assert score >= 0.5, f"identical premise/hypothesis should not contradict, got {score}"
