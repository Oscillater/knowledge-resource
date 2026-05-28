"""Smoke tests for `scripts/wice_bm25_tune.py`.

We don't import the script (it's CLI-only); we replicate its core
sweep + score path to verify the protocol behavior on a toy dataset.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.data.schema import Citation, Prediction, Sample
from src.eval.wice_scorer import score_wice


def _toy_sample(sid: str, n_sent: int, gold_groups: list[list[int]], label: str):
    return Sample(
        sample_id=sid,
        question="",
        answer="claim text",
        gold_citations=[],  # union form not needed; scorer reads wice_gold_groups
        meta={"wice_label": label, "wice_gold_groups": gold_groups, "dataset": "wice"},
    )


def _sweep(samples, score_lists, taus):
    """Mirror the main loop in wice_bm25_tune.py for testing."""
    out = []
    for tau in taus:
        preds = []
        for s, scores in zip(samples, score_lists):
            picked = np.where(scores > tau)[0].tolist()
            cites = [Citation(chunk_ids=[f"wice::sent::{i}"]) for i in picked]
            preds.append(Prediction(sample_id=s.sample_id, predicted_citations=cites))
        result = score_wice(preds, samples)
        out.append({"tau": float(tau), "f1": result["macro_f1"],
                    "p": result["macro_precision"], "r": result["macro_recall"]})
    return out


def test_tau_zero_predicts_everything_high_recall():
    """At τ=0 (predict every sentence with score>0), recall ~ 1.0 on supported."""
    samples = [_toy_sample("s1", 10, [[3]], "supported")]
    # All scores positive: predict all → R=1.0, P=0.1
    scores = np.array([0.5] * 10, dtype=np.float32)
    rows = _sweep(samples, [scores], [0.0])
    assert rows[0]["r"] == pytest.approx(1.0)
    assert rows[0]["p"] == pytest.approx(0.1)


def test_tau_above_max_predicts_nothing_zero_f1_on_supported():
    """At τ above max score, no predictions → F1=0 on supported claims."""
    samples = [_toy_sample("s1", 10, [[3]], "supported")]
    scores = np.array([0.5] * 10, dtype=np.float32)
    rows = _sweep(samples, [scores], [0.9])
    assert rows[0]["f1"] == 0.0


def test_tau_sweep_picks_oracle_threshold():
    """Single sample where only gold sentence has high score:
    optimal τ is anywhere between non-gold max and gold score.
    Sweep should report F1=1.0 at that τ."""
    samples = [_toy_sample("s1", 5, [[2]], "supported")]
    # gold index 2 scores 0.9; others 0.3
    scores = np.array([0.3, 0.3, 0.9, 0.3, 0.3], dtype=np.float32)
    rows = _sweep(samples, [scores], np.linspace(0.0, 1.0, 11))
    best = max(rows, key=lambda r: r["f1"])
    assert best["f1"] == pytest.approx(1.0)
    assert 0.3 < best["tau"] < 0.9


def test_not_supported_counted_separately():
    """not_supported samples don't affect macro F1; they show up in
    not_supported_zero_cite_rate when τ blocks all preds."""
    samples = [
        _toy_sample("s1", 5, [[2]], "supported"),
        _toy_sample("s2", 5, [[]], "not_supported"),
    ]
    # s1: gold=2 scores 0.9, others 0.1
    # s2: all 0.1 (no gold)
    score_lists = [
        np.array([0.1, 0.1, 0.9, 0.1, 0.1], dtype=np.float32),
        np.array([0.1] * 5, dtype=np.float32),
    ]
    # τ=0.5 → s1 picks only sentence 2 (F1=1.0); s2 picks nothing (zero-cite correct)
    preds = []
    for s, scores in zip(samples, score_lists):
        picked = np.where(scores > 0.5)[0].tolist()
        cites = [Citation(chunk_ids=[f"wice::sent::{i}"]) for i in picked]
        preds.append(Prediction(sample_id=s.sample_id, predicted_citations=cites))
    result = score_wice(preds, samples)
    assert result["n_samples"] == 1  # only the supported sample
    assert result["macro_f1"] == pytest.approx(1.0)
    assert result["not_supported_n"] == 1
    assert result["not_supported_zero_cite_rate"] == pytest.approx(1.0)
