"""Tests for LongBench-Cite parser + permissive `to_internal_schema`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data.longbench_cite import (
    chunk_text,
    load_longbench_cite,
    parse_longbench_cite_record,
    to_internal_schema,
)


# ---------------------------------------------------------------------------
# Permissive fixture loader (`to_internal_schema`)
# ---------------------------------------------------------------------------


def test_chunk_ids_list_mapping():
    raw = [
        {
            "id": "s0",
            "question": "Q?",
            "answer": "A.",
            "docs": [{"doc_id": "d0", "title": "T", "text": "alpha " * 250 + "beta " * 50}],
            "citations": [{"chunk_ids": ["d0::c0"], "relation": "quotation"}],
        }
    ]
    samples = to_internal_schema(raw)
    assert len(samples) == 1
    s = samples[0]
    assert s.gold_citations and s.gold_citations[0].chunk_ids == ["d0::c0"]
    assert s.gold_citations[0].relation == "quotation"


def test_doc_id_plus_chunk_index_mapping():
    text = " ".join(f"w{i}" for i in range(450))  # > 2 chunks at size 200
    raw = [
        {
            "sample_id": "s1",
            "question": "Q?",
            "answer": "A.",
            "docs": [{"doc_id": "d1", "text": text}],
            "evidence": [{"doc_id": "d1", "chunk_index": 1}],
        }
    ]
    s = to_internal_schema(raw)[0]
    assert len(s.docs[0].chunks) >= 2
    assert s.gold_citations and s.gold_citations[0].chunk_ids == [s.docs[0].chunks[1].chunk_id]


def test_no_citations_yields_empty_list():
    raw = [{"id": "s3", "question": "Q", "answer": "A", "docs": [{"doc_id": "d3", "text": "hello"}]}]
    s = to_internal_schema(raw)[0]
    assert s.gold_citations == []


def test_unknown_relation_falls_back_to_quotation():
    raw = [
        {
            "id": "s4",
            "question": "Q",
            "answer": "A",
            "docs": [{"doc_id": "d4", "text": "hello"}],
            "citations": [{"chunk_ids": ["d4::c0"], "relation": "weird"}],
        }
    ]
    s = to_internal_schema(raw)[0]
    assert s.gold_citations[0].relation == "quotation"


# ---------------------------------------------------------------------------
# LongBench-Cite parser
# ---------------------------------------------------------------------------


def test_parse_longbench_cite_record_en():
    row = {
        "query": "What color is the sky?",
        "context": "the sky is blue " * 100,
        "answer": "Blue.",
        "dataset": "longbench-chat",
        "language": "en",
        "idx": 7,
    }
    s = parse_longbench_cite_record(row)
    assert s.sample_id == "longbench-chat::7"
    assert s.question == "What color is the sky?"
    assert s.answer == "Blue."
    assert s.gold_citations == []
    assert len(s.docs) == 1
    assert s.docs[0].chunks  # non-empty
    # whitespace tokenizer at size=200 → 400 tokens splits into 2 chunks
    assert len(s.docs[0].chunks) >= 2


def test_parse_longbench_cite_record_zh_chunks_by_char():
    # 1500 Chinese characters; should chunk into ceil(1500/200) = 8 chunks
    text = "天空是蓝色的。" * 250  # 7 chars × 250 = 1750
    row = {
        "query": "天空什么颜色？",
        "context": text,
        "answer": "蓝色。",
        "dataset": "dureader",
        "language": "zh",
        "idx": 3,
    }
    s = parse_longbench_cite_record(row)
    assert s.sample_id == "dureader::3"
    chunks = s.docs[0].chunks
    assert len(chunks) >= 5
    # each chunk should be ~200 chars (last may be shorter)
    assert all(len(c.text) <= 200 for c in chunks)
    assert chunks[0].text != "" and "天空" in chunks[0].text


def test_load_longbench_cite_filters_and_limits(tmp_path: Path):
    rows = [
        {"query": "Q1", "context": "ctx1", "answer": "A1", "dataset": "hotpotqa", "language": "en", "idx": 0},
        {"query": "Q2", "context": "ctx2", "answer": "A2", "dataset": "dureader", "language": "zh", "idx": 1},
        {"query": "Q3", "context": "ctx3", "answer": "A3", "dataset": "hotpotqa", "language": "en", "idx": 2},
    ]
    p = tmp_path / "lbc.json"
    p.write_text(json.dumps(rows), encoding="utf-8")

    all_s = load_longbench_cite(p)
    assert len(all_s) == 3

    only_hp = load_longbench_cite(p, datasets=["hotpotqa"])
    assert len(only_hp) == 2
    assert all(s.sample_id.startswith("hotpotqa::") for s in only_hp)

    limited = load_longbench_cite(p, limit=2)
    assert len(limited) == 2


def test_chunk_text_zh_branch_directly():
    chunks = chunk_text("d0", "啊" * 450, size=200, language="zh")
    assert len(chunks) == 3
    assert len(chunks[0].text) == 200
    assert len(chunks[2].text) == 50
