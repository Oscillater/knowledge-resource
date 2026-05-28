"""Tests for scripts.run_vericite_official — parser-only (no vendor invocation).

The vendor subprocess path needs a GPU server (vLLM + TRUE-T5-XXL) and is
covered by integration smoke tests there. Here we exercise the pure-Python
parser that converts vendor JSON to our Prediction schema.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

# Load the script as a module despite living in `scripts/`.
_SPEC = importlib.util.spec_from_file_location(
    "run_vericite_official",
    Path(__file__).resolve().parent.parent / "scripts" / "run_vericite_official.py",
)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["run_vericite_official"] = _MOD
_SPEC.loader.exec_module(_MOD)

vendor_json_to_predictions = _MOD.vendor_json_to_predictions
_parse_cited_answer = _MOD._parse_cited_answer
_model_slug = _MOD._model_slug
_slice_asqa = _MOD._slice_asqa


def test_model_slug():
    assert _model_slug("meta-llama/Meta-Llama-3-8B-Instruct") == "Meta-Llama-3-8B-Instruct"
    assert _model_slug("Qwen2.5-7B") == "Qwen2.5-7B"


def test_slice_asqa(tmp_path: Path):
    src = tmp_path / "in.json"
    src.write_text(json.dumps([{"sample_id": i, "question": f"q{i}"} for i in range(10)]))
    out = tmp_path / "out.json"
    n = _slice_asqa(src, limit=3, out_path=out)
    assert n == 3
    data = json.loads(out.read_text())
    assert [r["sample_id"] for r in data] == [0, 1, 2]


def test_parse_simple_single_cite():
    output = "The capital of France is Paris [1]. It is also the most populous city."
    statements, pred_cites = _parse_cited_answer(output, sample_id="42", ndoc=5)
    assert len(statements) == 2
    assert statements[0].statement == "The capital of France is Paris ."
    assert len(statements[0].citation) == 1
    assert statements[0].citation[0].cite == "[1]"
    assert statements[0].citation[0].st_sent == 0
    # second sentence has no cite
    assert statements[1].citation == []
    # one cite → one predicted_citation
    assert len(pred_cites) == 1
    assert pred_cites[0].chunk_ids == ["asqa::42::d0"]
    assert pred_cites[0].relation == "quotation"


def test_parse_multiple_cites_in_one_sentence():
    output = "Both Bell [1] and Meucci [2][3] have been credited."
    statements, pred_cites = _parse_cited_answer(output, sample_id="x", ndoc=5)
    assert len(statements) == 1
    assert len(statements[0].citation) == 3
    assert [c.cite for c in statements[0].citation] == ["[1]", "[2]", "[3]"]
    assert len(pred_cites) == 3
    assert pred_cites[0].chunk_ids == ["asqa::x::d0"]
    assert pred_cites[1].chunk_ids == ["asqa::x::d1"]
    assert pred_cites[2].chunk_ids == ["asqa::x::d2"]


def test_parse_drops_out_of_range_cites():
    output = "Wrong doc index [99]. And valid one [2]."
    statements, pred_cites = _parse_cited_answer(output, sample_id="x", ndoc=5)
    assert len(statements) == 2
    assert statements[0].citation == []  # [99] dropped
    assert len(statements[1].citation) == 1
    assert statements[1].citation[0].cite == "[2]"
    assert len(pred_cites) == 1
    assert pred_cites[0].chunk_ids == ["asqa::x::d1"]


def test_parse_empty_output():
    statements, pred_cites = _parse_cited_answer("", sample_id="x", ndoc=5)
    assert statements == []
    assert pred_cites == []


def test_parse_no_cites():
    output = "This is a plain answer. It has no citations."
    statements, pred_cites = _parse_cited_answer(output, sample_id="x", ndoc=5)
    assert len(statements) == 2
    assert all(s.citation == [] for s in statements)
    assert pred_cites == []


def test_vendor_json_to_predictions(tmp_path: Path):
    vendor_json = {
        "args": {"some": "arg"},
        "data": [
            {
                "sample_id": 42,
                "question": "Who invented the telephone?",
                "answer": "Bell.",
                "output": "Alexander Graham Bell invented the telephone [1].",
            },
            {
                "sample_id": -99,
                "question": "What is the capital?",
                "answer": "Paris.",
                "output": "Paris is the capital [3]. It is famous [2].",
            },
        ],
    }
    p = tmp_path / "vendor.json"
    p.write_text(json.dumps(vendor_json))
    preds = vendor_json_to_predictions(p, ndoc=5)

    assert len(preds) == 2
    assert preds[0].sample_id == "asqa::42"
    assert preds[0].dataset == "asqa"
    assert preds[0].query == "Who invented the telephone?"
    assert len(preds[0].statements) == 1
    assert preds[0].statements[0].citation[0].cite == "[1]"
    assert preds[0].predicted_citations[0].chunk_ids == ["asqa::42::d0"]

    assert preds[1].sample_id == "asqa::-99"
    assert len(preds[1].statements) == 2
    assert preds[1].predicted_citations[0].chunk_ids == ["asqa::-99::d2"]  # [3] → d2
    assert preds[1].predicted_citations[1].chunk_ids == ["asqa::-99::d1"]  # [2] → d1


def test_vendor_json_tolerates_flat_list(tmp_path: Path):
    # In case vendor someday drops the {"args", "data": [...]} wrapping.
    p = tmp_path / "flat.json"
    p.write_text(json.dumps([{
        "sample_id": 1, "question": "Q?", "answer": "A.", "output": "X [1]."
    }]))
    preds = vendor_json_to_predictions(p, ndoc=5)
    assert len(preds) == 1
    assert preds[0].sample_id == "asqa::1"
