"""Tests for vendored postprocess (statement+citation parsing)."""

from src.attribution.postprocess import postprocess
from src.utils.text_split import text_split_by_punctuation


def test_postprocess_single_statement_with_cite():
    context = "The sky is blue. Grass is green. Water is wet."
    sents = text_split_by_punctuation(context, return_dict=True)
    answer = "<statement>Sky is blue.<cite>[0-0]</cite></statement>"
    out = postprocess(answer, context, sents)
    assert len(out) == 1
    assert out[0]["statement"] == "Sky is blue."
    assert len(out[0]["citation"]) == 1
    assert out[0]["citation"][0]["st_sent"] == 0
    assert out[0]["citation"][0]["ed_sent"] == 0
    assert "sky is blue" in out[0]["citation"][0]["cite"].lower()


def test_postprocess_multi_statement():
    context = "A is one. B is two. C is three."
    sents = text_split_by_punctuation(context, return_dict=True)
    answer = (
        "<statement>First.<cite>[0-0]</cite></statement>"
        "<statement>Second.<cite>[1-1]</cite></statement>"
    )
    out = postprocess(answer, context, sents)
    assert len(out) == 2
    assert out[0]["citation"][0]["st_sent"] == 0
    assert out[1]["citation"][0]["st_sent"] == 1


def test_postprocess_empty_citation():
    context = "Sentence one. Sentence two."
    sents = text_split_by_punctuation(context, return_dict=True)
    answer = "<statement>No citation here.</statement>"
    out = postprocess(answer, context, sents)
    assert len(out) == 1
    assert out[0]["citation"] == []
