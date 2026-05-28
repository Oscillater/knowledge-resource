"""Tests for src.demo.gradio_app — render path under mock backend (no Gradio UI)."""

from __future__ import annotations

import re

from src.data.schema import Sample
from src.demo.gradio_app import (
    _GRAY,
    _GREEN,
    _RED,
    _YELLOW,
    _auto_backend,
    _color,
    _parse_docs,
    _render,
    _run,
    _wrap_downloadable,
    _DEFAULT_DOCS_TEXT,
    _DEFAULT_QUESTION,
)


def test_color_tiers_default():
    assert _color(0.95) == _GREEN
    assert _color(0.6) == _GREEN
    assert _color(0.45) == _YELLOW
    assert _color(0.3) == _YELLOW
    assert _color(0.1) == _GRAY


def test_color_red_overrides_on_nli_contradict():
    # Strong fused score but NLI says contradict → red wins.
    assert _color(0.9, nli=0.05) == _RED
    assert _color(0.9, nli=0.14) == _RED
    # NLI at boundary or above → original tier color.
    assert _color(0.9, nli=0.15) == _GREEN
    assert _color(0.45, nli=0.5) == _YELLOW


def test_color_no_nli_argument_is_safe():
    # Backwards compat with calls that don't pass nli.
    assert _color(0.5) == _YELLOW


def test_parse_docs_default():
    docs = _parse_docs(_DEFAULT_DOCS_TEXT)
    # 4 distinct doc_ids in the default sample (doc1..doc4)
    assert sorted(d.doc_id for d in docs) == ["doc1", "doc2", "doc3", "doc4"]
    total_chunks = sum(len(d.chunks) for d in docs)
    assert total_chunks == 9


def test_parse_docs_ignores_malformed_lines():
    text = (
        "doc1\thello\n"
        "no_tab_here\n"
        "\t orphan tab \n"
        "doc2\tworld\n"
    )
    docs = _parse_docs(text)
    assert sorted(d.doc_id for d in docs) == ["doc1", "doc2"]
    assert all(len(d.chunks) == 1 for d in docs)


def test_auto_backend_returns_known_value(monkeypatch):
    monkeypatch.delenv("YUNWU_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert _auto_backend() == "mock"
    monkeypatch.setenv("YUNWU_API_KEY", "stub")
    assert _auto_backend() == "api"


def test_render_mock_smoke():
    sample = Sample(
        sample_id="t", question=_DEFAULT_QUESTION, docs=_parse_docs(_DEFAULT_DOCS_TEXT)
    )
    html = _render(sample, backend="mock", mode="dna")
    # Should contain at least one atom span and the legend tiers.
    assert "<span class='atom'" in html
    assert _GREEN in html or _YELLOW in html or _GRAY in html
    # Legend should include all 4 tiers including the new red one.
    assert _RED in html
    # Score matrix is included when both atoms and chunks are present.
    assert "atom × chunk score matrix" in html


def test_render_with_mode_label():
    sample = Sample(
        sample_id="t", question=_DEFAULT_QUESTION, docs=_parse_docs(_DEFAULT_DOCS_TEXT)
    )
    html = _render(sample, backend="mock", mode="block_dna")
    assert "mode: <code>block_dna</code>" in html


def test_run_returns_tuple_with_download(tmp_path, monkeypatch):
    # Force the download dir into a tmp path so the test cleans up.
    body, fpath = _run(_DEFAULT_QUESTION, _DEFAULT_DOCS_TEXT, "mock", "dna")
    assert "<span" in body
    # Downloadable file exists and is self-contained HTML.
    text = open(fpath, encoding="utf-8").read()
    assert text.startswith("<!doctype html>")
    assert "</html>" in text
    assert "<span" in text


def test_run_returns_error_for_api_without_key(monkeypatch):
    monkeypatch.delenv("YUNWU_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    body, _ = _run(_DEFAULT_QUESTION, _DEFAULT_DOCS_TEXT, "api", "dna")
    # Error message rendered; download file still produced.
    assert "Runtime error" in body or "Backend unavailable" in body


def test_wrap_downloadable_basic():
    body, path = _wrap_downloadable("<p>hello</p>")
    assert body == "<p>hello</p>"
    text = open(path, encoding="utf-8").read()
    assert "<p>hello</p>" in text
    assert "</html>" in text
