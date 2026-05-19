"""Tests for the expanded sentence-level PRF scorer in `src/eval/legacy_prf.py`."""

from __future__ import annotations

import pytest

from src.data.schema import Citation, Prediction, Sample
from src.eval.legacy_prf import (
    citation_prf,
    citation_prf_full,
    citation_prf_with_relation,
    paired_bootstrap_f1,
)


def _mk(sid: str, gold: list[str], pred: list[str], meta: dict | None = None):
    return (
        Sample(
            sample_id=sid,
            question="q",
            gold_citations=[Citation(chunk_ids=gold)],
            meta=meta or {},
        ),
        Prediction(
            sample_id=sid,
            predicted_citations=[Citation(chunk_ids=pred)],
        ),
    )


def test_citation_prf_full_corpus_vs_sample_macro():
    """3 samples — corpus-micro and sample-macro must give the expected gap.

    sample 1: gold {a,b}, pred {a,b}              -> F1 = 1.0
    sample 2: gold {a,b}, pred {a,b}              -> F1 = 1.0
    sample 3: gold {1..20}, pred {1,2,3,4}        -> F1 = 8/(8+16) recall-ish
                                                     P=1.0, R=0.2, F1=2*1*0.2/1.2 = 0.333

    corpus-micro  TP=2+2+4=8, FP=0, FN=0+0+16=16  -> P=1.0, R=8/24=0.333, F1=0.50
    sample-macro  (1.0 + 1.0 + 0.333) / 3 = 0.778
    """
    pairs = [
        _mk("s1", ["a", "b"], ["a", "b"]),
        _mk("s2", ["a", "b"], ["a", "b"]),
        _mk("s3", [str(i) for i in range(20)], ["0", "1", "2", "3"]),
    ]
    gold = [p[0] for p in pairs]
    preds = [p[1] for p in pairs]

    out = citation_prf_full(preds, gold)
    assert out["corpus_micro"]["f1"] == pytest.approx(0.5, abs=1e-6)
    assert out["sample_macro"]["f1"] == pytest.approx((1.0 + 1.0 + 1 / 3) / 3, abs=1e-6)
    assert out["sample_macro"]["n_samples"] == 3
    assert out["corpus_micro"]["n_samples"] == 3
    assert out["corpus_micro"]["tp"] == 8
    assert out["corpus_micro"]["fn"] == 16


def test_by_bucket_split():
    """sample.meta["difficulty"] partitions sample-macro F1 per bucket."""
    pairs = [
        _mk("s1", ["a"], ["a"], meta={"difficulty": "synonym"}),       # F1=1.0
        _mk("s2", ["a"], ["b"], meta={"difficulty": "synonym"}),       # F1=0.0
        _mk("s3", ["a", "b"], ["a", "b"], meta={"difficulty": "inference"}),  # F1=1.0
    ]
    out = citation_prf_full([p[1] for p in pairs], [p[0] for p in pairs])
    assert set(out["by_bucket"].keys()) == {"synonym", "inference"}
    assert out["by_bucket"]["synonym"]["f1"] == pytest.approx(0.5)
    assert out["by_bucket"]["synonym"]["n_samples"] == 2
    assert out["by_bucket"]["inference"]["f1"] == pytest.approx(1.0)
    assert out["by_bucket"]["inference"]["n_samples"] == 1


def test_by_bucket_missing_key_falls_to_default():
    pairs = [_mk("s1", ["a"], ["a"])]
    out = citation_prf_full([p[1] for p in pairs], [p[0] for p in pairs])
    assert out["by_bucket"] == {"default": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "n_samples": 1}}


def test_paired_bootstrap_directional():
    """When pred F1 is uniformly higher than base, p_gt_0 → 1.0."""
    pred = [0.8] * 30
    base = [0.3] * 30
    out = paired_bootstrap_f1(pred, base, iters=2000)
    assert out["delta_mean"] == pytest.approx(0.5)
    assert out["p_gt_0"] == 1.0
    assert out["ci_lo"] == pytest.approx(0.5)
    assert out["ci_hi"] == pytest.approx(0.5)


def test_paired_bootstrap_no_diff_centers_at_zero():
    pred = [0.5, 0.6, 0.4, 0.7, 0.3] * 6
    base = list(pred)  # identical → Δ always 0
    out = paired_bootstrap_f1(pred, base, iters=500)
    assert out["delta_mean"] == 0.0
    assert out["p_gt_0"] == 0.0


def test_paired_bootstrap_length_mismatch_raises():
    with pytest.raises(ValueError):
        paired_bootstrap_f1([0.5, 0.5], [0.5], iters=100)


def test_backward_compat_legacy_citation_prf_unchanged():
    """The old `citation_prf(level='sentence')` still produces the same shape
    and matches what `citation_prf_full` reports as corpus-micro."""
    pairs = [
        _mk("s1", ["a", "b"], ["a"]),
        _mk("s2", ["c"], ["c", "d"]),
    ]
    preds = [p[1] for p in pairs]
    gold = [p[0] for p in pairs]
    legacy = citation_prf(preds, gold, level="sentence")
    full = citation_prf_full(preds, gold)
    assert legacy["precision"] == pytest.approx(full["corpus_micro"]["precision"])
    assert legacy["recall"] == pytest.approx(full["corpus_micro"]["recall"])
    assert legacy["f1"] == pytest.approx(full["corpus_micro"]["f1"])
    assert legacy["n_samples"] == full["corpus_micro"]["n_samples"]


# ---------------------------------------------------------------------------
# citation_prf_with_relation (TROVE-style 13-metric scorer)
# ---------------------------------------------------------------------------


def _mk_relational(sid: str, gold: list[tuple[str, str]], pred: list[tuple[str, str]]):
    """Build (Sample, Prediction) with explicit (chunk_id, relation) pairs."""
    return (
        Sample(
            sample_id=sid,
            question="q",
            gold_citations=[Citation(chunk_ids=[cid], relation=rel) for cid, rel in gold],
        ),
        Prediction(
            sample_id=sid,
            predicted_citations=[Citation(chunk_ids=[cid], relation=rel) for cid, rel in pred],
        ),
    )


def test_with_relation_perfect_match_avg_f1_one():
    """All cites tracked AND relations agree → every metric is 1.0."""
    pairs = [
        _mk_relational(
            "s1",
            gold=[("a", "quotation"), ("b", "inference")],
            pred=[("a", "quotation"), ("b", "inference")],
        ),
    ]
    out = citation_prf_with_relation([p[1] for p in pairs], [p[0] for p in pairs])
    for k in ("macro_track_f1", "macro_relation_f1", "micro_track_f1", "micro_relation_f1"):
        assert out[k] == pytest.approx(1.0)
    assert out["avg_f1"] == pytest.approx(1.0)
    # Confusion matrix: 1 quotation, 1 inference, on the diagonal
    assert out["confusion_matrix"]["quotation"]["quotation"] == 1
    assert out["confusion_matrix"]["inference"]["inference"] == 1
    assert out["confusion_matrix"]["compression"]["compression"] == 0


def test_with_relation_tracks_but_misclassifies():
    """Cite is right but relation is wrong → Track=1.0, Relation=0.0."""
    pairs = [
        _mk_relational(
            "s1",
            gold=[("a", "inference")],
            pred=[("a", "quotation")],
        )
    ]
    out = citation_prf_with_relation([p[1] for p in pairs], [p[0] for p in pairs])
    assert out["macro_track_f1"] == pytest.approx(1.0)
    assert out["micro_track_f1"] == pytest.approx(1.0)
    assert out["macro_relation_f1"] == pytest.approx(0.0)
    assert out["micro_relation_f1"] == pytest.approx(0.0)
    # Confusion: gold=inference, pred=quotation
    assert out["confusion_matrix"]["inference"]["quotation"] == 1
    assert out["confusion_matrix"]["inference"]["inference"] == 0


def test_with_relation_partial_track_partial_relation():
    """Mixed case verifies P/R math.

    gold = {a:Quotation, b:Inference, c:Compression}
    pred = {a:Quotation,   c:Quotation, d:Inference}
      tracked   = {a, c}            -> 2 correct
      relation  = {a}               -> 1 correct (c is mis-classified)
      pred size = 3, gold size = 3
      track_p = 2/3, track_r = 2/3, track_f1 = 2/3
      rel_p   = 1/3, rel_r   = 1/3, rel_f1   = 1/3
    """
    pairs = [
        _mk_relational(
            "s1",
            gold=[("a", "quotation"), ("b", "inference"), ("c", "compression")],
            pred=[("a", "quotation"), ("c", "quotation"), ("d", "inference")],
        )
    ]
    out = citation_prf_with_relation([p[1] for p in pairs], [p[0] for p in pairs])
    assert out["macro_track_p"] == pytest.approx(2 / 3)
    assert out["macro_track_r"] == pytest.approx(2 / 3)
    assert out["macro_track_f1"] == pytest.approx(2 / 3)
    assert out["macro_relation_f1"] == pytest.approx(1 / 3)
    assert out["micro_track_f1"] == pytest.approx(2 / 3)
    assert out["micro_relation_f1"] == pytest.approx(1 / 3)
    assert out["avg_f1"] == pytest.approx((2 / 3 + 2 / 3 + 1 / 3 + 1 / 3) / 4)
    # Confusion: gold=compression, pred=quotation on chunk c
    assert out["confusion_matrix"]["compression"]["quotation"] == 1


def test_with_relation_missing_predictions_for_sample():
    pairs = [
        _mk_relational("s1", gold=[("a", "quotation")], pred=[]),  # zero recall
        _mk_relational("s2", gold=[("b", "inference")], pred=[("b", "inference")]),
    ]
    out = citation_prf_with_relation([p[1] for p in pairs], [p[0] for p in pairs])
    # Macro averages per-sample: (0 + 1)/2 = 0.5 for both track recall and rel recall
    assert out["macro_track_r"] == pytest.approx(0.5)
    assert out["macro_relation_r"] == pytest.approx(0.5)
    assert out["n_samples"] == 2


def test_with_relation_skips_unaligned_predictions():
    pairs = [_mk_relational("s1", gold=[("a", "quotation")], pred=[("a", "quotation")])]
    # Extra prediction with no matching gold sample - silently skipped.
    extra = Prediction(sample_id="s2",
                       predicted_citations=[Citation(chunk_ids=["x"], relation="inference")])
    out = citation_prf_with_relation([pairs[0][1], extra], [pairs[0][0]])
    assert out["n_samples"] == 1
    assert out["macro_track_f1"] == pytest.approx(1.0)
