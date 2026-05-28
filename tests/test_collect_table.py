"""Tests for scripts.collect_table — pure parser, no shell invocation."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "collect_table",
    Path(__file__).resolve().parent.parent / "scripts" / "collect_table.py",
)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["collect_table"] = _MOD
_SPEC.loader.exec_module(_MOD)

_extract_headline_f1 = _MOD._extract_headline_f1
_extract_extras = _MOD._extract_extras
find_score_files = _MOD.find_score_files
render_markdown = _MOD.render_markdown


def test_extract_f1_minicheck_shape():
    d = {"avg_citation_f1": 0.412, "avg_citation_recall": 0.4, "avg_citation_precision": 0.45}
    assert _extract_headline_f1(d) == 0.412


def test_extract_f1_trove_shape():
    d = {"trove_official": {"avg_f1": 0.2343, "macro_track_f1": 0.33}, "legacy_prf": {}}
    assert _extract_headline_f1(d) == 0.2343


def test_extract_f1_legacy_prf_shape():
    d = {"scorer": "prf", "citation": {"f1": 0.385, "precision": 0.4, "recall": 0.37}}
    assert _extract_headline_f1(d) == 0.385


def test_extract_f1_per_sample_shape():
    d = {"citation_f1": 0.55, "sample_id": "x::1"}
    assert _extract_headline_f1(d) == 0.55


def test_extract_f1_unrecognized_returns_none():
    assert _extract_headline_f1({"foo": "bar"}) is None
    assert _extract_headline_f1({}) is None


def test_extract_extras_includes_scorer():
    d = {"scorer": "minicheck", "judge_model": "MiniCheck-Flan-T5-Large", "n_total": 50}
    e = _extract_extras(d)
    assert e["scorer"] == "minicheck"
    assert e["judge_model"] == "MiniCheck-Flan-T5-Large"
    assert e["n_total"] == "50"


def test_extract_extras_per_dataset_n():
    d = {
        "scorer": "minicheck",
        "scores": {"longbench-chat": {"n": 50.0, "citation_f1": 0.41}},
    }
    e = _extract_extras(d)
    assert "longbench-chat=50" in e["per_dataset_n"]


def test_find_score_files_walks_dataset_dirs(tmp_path: Path):
    ds = tmp_path / "lbc"
    ds.mkdir()
    (ds / "B2_longcite.score.json").write_text(
        json.dumps({"scorer": "minicheck", "avg_citation_f1": 0.614})
    )
    (ds / "M2_block.score.json").write_text(
        json.dumps({"scorer": "minicheck", "avg_citation_f1": 0.410})
    )
    trove_dir = tmp_path / "trove"
    trove_dir.mkdir()
    (trove_dir / "M2.score.json").write_text(
        json.dumps({"trove_official": {"avg_f1": 0.234}})
    )

    table = find_score_files(tmp_path)
    assert set(table.keys()) == {"lbc", "trove"}
    assert table["lbc"]["B2_longcite"]["f1"] == 0.614
    assert table["lbc"]["M2_block"]["f1"] == 0.410
    assert table["trove"]["M2"]["f1"] == 0.234


def test_find_score_files_handles_empty_root(tmp_path: Path):
    table = find_score_files(tmp_path)
    assert table == {}


def test_find_score_files_skips_unparseable(tmp_path: Path):
    ds = tmp_path / "lbc"
    ds.mkdir()
    (ds / "good.score.json").write_text(json.dumps({"avg_citation_f1": 0.5}))
    (ds / "bad.score.json").write_text("not json")
    table = find_score_files(tmp_path)
    # Bad entry skipped silently; good entry retained.
    assert "good" in table["lbc"]
    assert "bad" not in table["lbc"]


def test_render_markdown_basic_table():
    table = {
        "lbc": {
            "B2": {"f1": 0.61, "scorer": "minicheck"},
            "M2": {"f1": 0.41, "scorer": "minicheck"},
        },
        "trove": {
            "M2": {"f1": 0.23, "scorer": "trove_official"},
        },
    }
    md = render_markdown(table)
    # 2-D headline table includes both datasets as columns
    assert "| lbc | trove |" in md
    # All methods appear as rows
    assert "| B2 |" in md
    assert "| M2 |" in md
    # Missing cells rendered as em-dash
    assert "—" in md
    # F1 formatted to 4 decimals
    assert "0.6100" in md
    assert "0.4100" in md
    assert "0.2300" in md
    # Per-cell footer
    assert "## Per-cell details" in md
    assert "### lbc" in md
    assert "### trove" in md


def test_render_markdown_empty():
    md = render_markdown({})
    assert "no score files" in md


def test_render_markdown_method_strips_score_suffix(tmp_path: Path):
    """Method names should drop the trailing `.score` from `<method>.score.json`."""
    ds = tmp_path / "lbc"
    ds.mkdir()
    (ds / "B2_longcite.score.json").write_text(json.dumps({"avg_citation_f1": 0.61}))
    table = find_score_files(tmp_path)
    methods = list(table["lbc"].keys())
    assert methods == ["B2_longcite"]
    assert ".score" not in methods[0]
