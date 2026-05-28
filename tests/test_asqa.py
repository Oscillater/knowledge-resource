"""Tests for src.data.asqa — small synthetic record, no real ASQA file load."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from src.data.asqa import _DEFAULT_TOPK, _doc_text, load_asqa, parse_asqa_record


def _mk_record(qid: int = 42, n_docs: int = 10) -> dict:
    return {
        "sample_id": qid,
        "question": "What is the capital of France?",
        "answer": "The capital of France is Paris.",
        "qa_pairs": [
            {
                "context": "...",
                "question": "What is the capital of France?",
                "short_answers": ["Paris", "Paris, France"],
                "wikipage": "Paris",
            }
        ],
        "wikipages": [],
        "annotations": [
            {"knowledge": [], "long_answer": "Paris is the capital and largest city of France."},
            {"knowledge": [], "long_answer": "France's capital is Paris."},
        ],
        "docs": [
            {"id": f"psg{i}", "title": f"Title {i}", "text": f"Body {i}", "score": 1.0 - i * 0.1}
            for i in range(n_docs)
        ],
    }


def test_doc_text_concat():
    assert _doc_text({"title": "T", "text": "Body"}) == "Title: T\nBody"
    assert _doc_text({"title": "", "text": "Body"}) == "Body"
    assert _doc_text({"title": None, "text": "Body"}) == "Body"
    assert _doc_text({"title": " T ", "text": " Body "}) == "Title: T\nBody"


def test_parse_basic_record():
    rec = _mk_record(qid=42, n_docs=10)
    s = parse_asqa_record(rec)
    assert s.sample_id == "asqa::42"
    assert s.question == "What is the capital of France?"
    assert s.answer == "Paris is the capital and largest city of France."  # first annotation
    assert len(s.docs) == _DEFAULT_TOPK == 5
    assert s.docs[0].doc_id == "asqa::42::d0"
    assert s.docs[0].title == "Title 0"
    assert s.docs[0].text == "Title: Title 0\nBody 0"
    assert s.gold_citations == []
    assert s.meta["dataset"] == "asqa"
    assert s.meta["language"] == "en"
    assert s.meta["short_answers"] == ["Paris", "Paris, France"]
    assert s.meta["n_docs_available"] == 10
    assert s.meta["top_k"] == 5


def test_topk_override():
    rec = _mk_record(n_docs=10)
    s = parse_asqa_record(rec, top_k=3)
    assert len(s.docs) == 3
    assert s.meta["top_k"] == 3


def test_topk_exceeds_available():
    rec = _mk_record(n_docs=2)
    s = parse_asqa_record(rec, top_k=5)
    assert len(s.docs) == 2  # truncated to what's available
    assert s.meta["n_docs_available"] == 2


def test_answer_fallback_to_top_level():
    rec = _mk_record()
    rec["annotations"] = []
    s = parse_asqa_record(rec)
    assert s.answer == "The capital of France is Paris."


def test_answer_fallback_when_annotation_empty():
    rec = _mk_record()
    rec["annotations"] = [{"knowledge": [], "long_answer": ""}]
    s = parse_asqa_record(rec)
    assert s.answer == "The capital of France is Paris."


def test_sample_id_handles_negative_int():
    rec = _mk_record(qid=-7013890438520559398)
    s = parse_asqa_record(rec)
    assert s.sample_id == "asqa::-7013890438520559398"


def test_load_jsonfile_with_limit():
    rec_a = _mk_record(qid=1)
    rec_b = _mk_record(qid=2)
    rec_c = _mk_record(qid=3)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "asqa.json"
        path.write_text(json.dumps([rec_a, rec_b, rec_c]), encoding="utf-8")

        all_samples = load_asqa(path)
        assert len(all_samples) == 3
        assert all_samples[0].sample_id == "asqa::1"

        limited = load_asqa(path, limit=2)
        assert len(limited) == 2
        assert [s.sample_id for s in limited] == ["asqa::1", "asqa::2"]


def test_load_rejects_non_list():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "bad.json"
        path.write_text(json.dumps({"foo": "bar"}), encoding="utf-8")
        with pytest.raises(ValueError, match="top-level list"):
            load_asqa(path)


def test_qa_pairs_preserved_in_meta():
    rec = _mk_record()
    s = parse_asqa_record(rec)
    assert s.meta["qa_pairs"] == rec["qa_pairs"]
    assert s.meta["annotations"] == rec["annotations"]
