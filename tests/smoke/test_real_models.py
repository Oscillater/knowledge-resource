"""Optional CPU smoke tests for the real models. Run with `uv run pytest -m slow`."""

import pytest

pytestmark = pytest.mark.slow


def test_bge_sim_smoke():
    from src.attribution.signals.sim import BGESim

    s = BGESim()
    a = s.score("BM25 是检索方法", "BM25 是一种检索算法")
    b = s.score("BM25 是检索方法", "今天天气真好")
    assert a > b


def test_deberta_nli_smoke():
    from src.attribution.signals.nli import DebertaNLI

    s = DebertaNLI()
    a = s.score("It is a retrieval method", "BM25 is a retrieval method based on term frequency")
    b = s.score("It is unrelated to retrieval", "BM25 is a retrieval method based on term frequency")
    assert a > b
