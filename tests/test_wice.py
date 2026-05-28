"""Tests for WiCE adapter + max-over-equivalent-gold-groups scorer."""

from __future__ import annotations

import pytest

from src.data.schema import Citation, Prediction, Sample
from src.data.wice import parse_wice_row
from src.eval.wice_scorer import score_wice


def _row(claim, evidence, supporting, label="supported", meta_id="t-1"):
    return {
        "claim": claim,
        "evidence": evidence,
        "supporting_sentences": supporting,
        "label": label,
        "meta": {"id": meta_id, "claim_title": "T", "claim_section": "S", "claim_context": "C"},
    }


def test_parse_basic():
    s = parse_wice_row(_row("c", ["a", "b", "c"], [[1]], "supported"))
    assert s.answer == "c"
    assert len(s.docs) == 1
    assert [ch.chunk_id for ch in s.docs[0].chunks] == ["wice::sent::0", "wice::sent::1", "wice::sent::2"]
    assert [c.chunk_ids for c in s.gold_citations] == [["wice::sent::1"]]
    assert s.meta["wice_label"] == "supported"
    assert s.meta["difficulty"] == "wice_supported"
    assert s.meta["wice_gold_groups"] == [[1]]


def test_parse_multi_equivalent_groups_flattens_to_union():
    """Gold groups [[8,29], [2,29]] → flat gold_citations covers union {2,8,29}."""
    s = parse_wice_row(_row("c", ["x"] * 30, [[8, 29], [2, 29]]))
    cids = sorted({cid for c in s.gold_citations for cid in c.chunk_ids})
    assert cids == ["wice::sent::2", "wice::sent::29", "wice::sent::8"]
    # Raw groups preserved for the WiCE scorer
    assert s.meta["wice_gold_groups"] == [[8, 29], [2, 29]]


def test_parse_not_supported_empty_gold():
    s = parse_wice_row(_row("c", ["x", "y"], [[]], label="not_supported"))
    assert s.gold_citations == []
    assert s.meta["wice_gold_groups"] == [[]]
    assert s.meta["difficulty"] == "wice_not_supported"


def test_scorer_max_over_groups():
    """Predicted {8,29} hits group [8,29] perfectly (F1=1.0); other groups
    give worse F1 — scorer must report max=1.0."""
    sample = Sample(
        sample_id="s1",
        question="",
        answer="c",
        gold_citations=[Citation(chunk_ids=[f"wice::sent::{i}"], relation="quotation") for i in (2, 8, 29)],
        meta={"wice_label": "supported", "wice_gold_groups": [[8, 29], [2, 29], [2, 8, 29]]},
    )
    pred = Prediction(
        sample_id="s1",
        predicted_citations=[Citation(chunk_ids=[f"wice::sent::{i}"]) for i in (8, 29)],
    )
    out = score_wice([pred], [sample])
    assert out["macro_f1"] == pytest.approx(1.0)
    assert out["macro_precision"] == pytest.approx(1.0)
    assert out["macro_recall"] == pytest.approx(1.0)
    assert out["n_samples"] == 1


def test_scorer_not_supported_zero_cite_credit():
    """Predicting 0 cites on not_supported → counts as correct (F1=1.0)."""
    sample = Sample(
        sample_id="s1", question="", answer="c", gold_citations=[],
        meta={"wice_label": "not_supported", "wice_gold_groups": [[]]},
    )
    pred = Prediction(sample_id="s1", predicted_citations=[])
    out = score_wice([pred], [sample])
    # not_supported is excluded from macro_f1 (paper: "supported or partially_supported")
    assert out["n_samples"] == 0
    assert out["not_supported_n"] == 1
    assert out["not_supported_zero_cite_rate"] == 1.0


def test_scorer_not_supported_penalized_for_predicting():
    sample = Sample(
        sample_id="s1", question="", answer="c", gold_citations=[],
        meta={"wice_label": "not_supported", "wice_gold_groups": [[]]},
    )
    pred = Prediction(
        sample_id="s1",
        predicted_citations=[Citation(chunk_ids=["wice::sent::5"])],
    )
    out = score_wice([pred], [sample])
    assert out["not_supported_zero_cite_rate"] == 0.0


def test_scorer_by_label_breakdown():
    samples = [
        Sample(sample_id=f"s{i}", question="", answer="c",
               gold_citations=[Citation(chunk_ids=[f"wice::sent::{i}"])],
               meta={"wice_label": lab, "wice_gold_groups": [[i]]})
        for i, lab in enumerate(["supported", "supported", "partially_supported", "not_supported"])
    ]
    samples[3].gold_citations = []
    samples[3].meta["wice_gold_groups"] = [[]]
    preds = [
        Prediction(sample_id="s0", predicted_citations=[Citation(chunk_ids=["wice::sent::0"])]),  # correct
        Prediction(sample_id="s1", predicted_citations=[Citation(chunk_ids=["wice::sent::99"])]),  # wrong
        Prediction(sample_id="s2", predicted_citations=[Citation(chunk_ids=["wice::sent::2"])]),  # correct
        Prediction(sample_id="s3", predicted_citations=[]),  # correct zero-cite
    ]
    out = score_wice(preds, samples)
    assert out["by_label"]["supported"]["f1"] == pytest.approx(0.5)
    assert out["by_label"]["partially_supported"]["f1"] == pytest.approx(1.0)
    assert out["by_label"]["not_supported"]["f1"] == pytest.approx(1.0)
    assert out["macro_f1"] == pytest.approx((1.0 + 0.0 + 1.0) / 3)  # 2 supported + 1 partial
