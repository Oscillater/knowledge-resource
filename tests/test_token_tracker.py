"""Tests for `src.telemetry.token_tracker`. Pure-CPU, no network."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.telemetry.token_tracker import (
    PRICE_PER_1K_USD,
    USD_TO_CNY,
    TokenUsageTracker,
)


def _fake_resp(prompt: int, completion: int):
    return SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
        )
    )


@pytest.fixture
def tr() -> TokenUsageTracker:
    return TokenUsageTracker()


def test_record_response_aggregates(tr):
    tr.record_response("gpt-4o-mini", _fake_resp(100, 20))
    tr.record_response("gpt-4o-mini", _fake_resp(50, 10))
    rows = tr.summary()
    assert len(rows) == 1
    r = rows[0]
    assert r["model"] == "gpt-4o-mini"
    assert r["n_calls"] == 2
    assert r["prompt_tok"] == 150
    assert r["completion_tok"] == 30
    # USD math: 150/1000 * 0.0021 + 30/1000 * 0.120
    p_price, c_price = PRICE_PER_1K_USD["gpt-4o-mini"]
    expected = 150 * p_price / 1000 + 30 * c_price / 1000
    assert r["usd"] == pytest.approx(expected, rel=1e-9)
    assert r["cny"] == pytest.approx(expected * USD_TO_CNY, rel=1e-9)
    assert r["known_price"] is True


def test_unknown_model_records_tokens_zero_cost(tr):
    tr.record_response("some-future-model", _fake_resp(1000, 200))
    rows = tr.summary()
    assert len(rows) == 1
    r = rows[0]
    assert r["prompt_tok"] == 1000
    assert r["completion_tok"] == 200
    assert r["usd"] == 0.0
    assert r["known_price"] is False


def test_missing_usage_field_no_op(tr):
    tr.record_response("gpt-4o-mini", SimpleNamespace())  # no .usage at all
    tr.record_response("gpt-4o-mini", SimpleNamespace(usage=None))
    tr.record_response(
        "gpt-4o-mini", SimpleNamespace(usage=SimpleNamespace(prompt_tokens=None, completion_tokens=None))
    )
    assert tr.summary() == []


def test_format_summary_empty_and_populated(tr):
    assert "no LLM calls recorded" in tr.format_summary()

    tr.record_response("gpt-4o-mini", _fake_resp(100, 20))
    out = tr.format_summary()
    assert "== Token usage summary ==" in out
    assert "gpt-4o-mini" in out
    assert "TOTAL" in out


def test_format_summary_marks_unknown_models(tr):
    tr.record_response("custom-private-llm", _fake_resp(50, 5))
    out = tr.format_summary()
    assert "unknown price" in out


def test_reset_clears_state(tr):
    tr.record_response("gpt-4o-mini", _fake_resp(100, 20))
    assert tr.summary()
    tr.reset()
    assert tr.summary() == []
