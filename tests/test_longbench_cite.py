"""Tests for LongBench-Cite raw → internal schema mapping.

We synthesise a few raw record shapes that LongBench-Cite-style datasets
tend to use (chunk_ids list / doc_id+chunk_index / doc_id+char span) and
verify each maps to non-empty `Sample.gold_citations`. The real dataset
download is network-gated and out of scope here.
"""

from __future__ import annotations

from src.data.longbench_cite import (
    parse_longcite_45k_record,
    to_internal_schema,
)


def test_chunk_ids_list_mapping():
    raw = [
        {
            "id": "s0",
            "question": "Q?",
            "answer": "A.",
            "docs": [
                {"doc_id": "d0", "title": "T", "text": "alpha " * 250 + "beta " * 50},
            ],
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


def test_doc_id_plus_char_span_mapping():
    text = " ".join(f"w{i}" for i in range(450))
    raw = [
        {
            "id": "s2",
            "question": "Q",
            "answer": "A",
            "docs": [{"doc_id": "d2", "text": text}],
            # span pointing roughly into the middle of the doc → 2nd chunk
            "evidence": [{"doc_id": "d2", "span": [len(text) // 2, len(text) // 2 + 10]}],
        }
    ]
    s = to_internal_schema(raw)[0]
    assert s.gold_citations
    assert s.gold_citations[0].chunk_ids  # at least one chunk matched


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
# LongCite-45k SFT-format parser
# ---------------------------------------------------------------------------

LONGCITE_PROMPT = (
    "Please answer the user's question based on the following document...\n\n"
    "[Document Start]\n"
    "<C0>The sky is blue.<C1>Grass is green.<C2>Water is wet.<C3>Fire is hot.\n"
    "[Document End]\n\n"
    "What color is the sky and what is grass?"
)
LONGCITE_RESPONSE = (
    "<statement>The sky is blue.<cite>[0-0]</cite></statement>"
    "<statement>Grass is green.<cite>[1-1]</cite></statement>"
)


def test_longcite_45k_parses_chunks_and_citations():
    sample = parse_longcite_45k_record(
        {"prompt": LONGCITE_PROMPT, "response": LONGCITE_RESPONSE}, sample_id="lc-test"
    )
    assert sample.sample_id == "lc-test"
    assert "What color is the sky" in sample.question
    chunks = sample.docs[0].chunks
    assert [c.chunk_id for c in chunks] == ["C0", "C1", "C2", "C3"]
    assert chunks[0].text == "The sky is blue."
    # answer should have <statement>/<cite> stripped
    assert "<statement>" not in sample.answer
    assert "<cite>" not in sample.answer
    assert "The sky is blue." in sample.answer
    # two citations, each pointing at one chunk
    assert len(sample.gold_citations) == 2
    assert sample.gold_citations[0].chunk_ids == ["C0"]
    assert sample.gold_citations[1].chunk_ids == ["C1"]


def test_longcite_45k_multi_chunk_range_expands():
    response = "<statement>Multi-source claim.<cite>[0-2][3-3]</cite></statement>"
    sample = parse_longcite_45k_record(
        {"prompt": LONGCITE_PROMPT, "response": response}, sample_id="lc-multi"
    )
    assert sample.gold_citations[0].chunk_ids == ["C0", "C1", "C2", "C3"]


def test_longcite_45k_no_statement_yields_empty_citations():
    sample = parse_longcite_45k_record(
        {"prompt": LONGCITE_PROMPT, "response": "Just a plain answer with no markup."},
        sample_id="lc-plain",
    )
    assert sample.gold_citations == []
    assert sample.answer == "Just a plain answer with no markup."


def test_longcite_45k_handles_missing_document_markers():
    # No [Document Start]/[Document End] — but still has <Cn> markers.
    prompt = "<C0>only sentence here.\nuser: question?"
    sample = parse_longcite_45k_record(
        {"prompt": prompt, "response": ""}, sample_id="lc-bare"
    )
    assert len(sample.docs[0].chunks) >= 1
    assert sample.docs[0].chunks[0].chunk_id == "C0"
