"""WiCE-style evidence retrieval scorer with max-over-equivalent-gold-groups.

WiCE annotators provide multiple equivalent gold sets per claim:
    supporting_sentences = [[8, 29], [2, 29], [2, 8, 29]]
meaning ANY of these sentence sets is acceptable as supporting evidence.

The official metric is::
    F1_claim = max_i F1(predicted_set, gold_set_i)
where gold_set_i ranges over equivalent groups stashed in
``sample.meta["wice_gold_groups"]`` by the adapter.

We also report ``label-bucketed`` recall/precision so the not_supported
(zero-cite) subset can be inspected separately — that's where adaptive cite
count buys us recall vs forced top-K methods.

Threshold τ tuning: the paper chooses τ that maximizes F1 on dev. We expose
``--tune-threshold`` to sweep τ over [0.0, 1.0] in steps. Without it we just
use whatever Pipeline produced.
"""

from __future__ import annotations

from typing import Any

from src.data.schema import Prediction, Sample


def _chunk_set(citations) -> set[int]:
    """Extract WiCE sentence indices from a list of Citation objects.

    chunk_id format is ``wice::sent::<idx>``; falls back to numeric tail
    if anything else (e.g. ``sent::<idx>`` from legacy paths).
    """
    out: set[int] = set()
    for c in citations:
        for cid in c.chunk_ids:
            tail = cid.rsplit("::", 1)[-1]
            try:
                out.add(int(tail))
            except ValueError:
                continue
    return out


def _prf(pred: set[int], gold: set[int]) -> dict[str, float]:
    if not pred and not gold:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not pred or not gold:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f1}


def score_wice(
    predictions: list[Prediction],
    gold: list[Sample],
) -> dict[str, Any]:
    """WiCE retrieval scorer mirroring the EMNLP 2023 paper protocol.

    Returns::
        {
          "macro_f1":        mean per-claim max-F1 over equivalent gold groups
                             (matches `max_i F1(Ŝ, S_i)` in the paper),
          "macro_precision": mean per-claim P at the argmax-F1 gold group,
          "macro_recall":    mean per-claim R at the argmax-F1 gold group,
          "n_samples":       claims that had >=1 nonempty gold group (paper
                             only evaluates supported / partially_supported),
          "by_label":        per-label breakdown (supported / partially_supported
                             / not_supported), each with F1/P/R/n,
          "per_sample":      [{sample_id, label, n_pred, n_gold_groups, best_f1, ...}],
        }

    not_supported claims are scored separately: predicted_set should be empty;
    we report "zero-cite accuracy" (fraction of not_supported claims where
    the model output 0 cites).
    """
    gold_by_id = {s.sample_id: s for s in gold}
    per_sample: list[dict] = []
    by_label: dict[str, list[dict]] = {}
    eval_pool: list[dict] = []  # claims with non-empty gold (paper eval set)

    not_supported_total = 0
    not_supported_zero_cite = 0

    for pred in predictions:
        g = gold_by_id.get(pred.sample_id)
        if g is None:
            continue
        meta = g.meta or {}
        label = str(meta.get("wice_label", ""))
        groups = meta.get("wice_gold_groups", []) or []
        pred_set = _chunk_set(pred.predicted_citations)

        if label == "not_supported":
            not_supported_total += 1
            zero = len(pred_set) == 0
            if zero:
                not_supported_zero_cite += 1
            rec = {
                "sample_id": pred.sample_id,
                "label": label,
                "n_pred": len(pred_set),
                "n_gold_groups": 0,
                "best_f1": 1.0 if zero else 0.0,
                "best_precision": 1.0 if zero else 0.0,
                "best_recall": 1.0 if zero else 0.0,
            }
            per_sample.append(rec)
            by_label.setdefault(label, []).append(rec)
            continue

        # supported / partially_supported: max-F1 over equivalent gold sets
        non_empty_groups = [set(g) for g in groups if g]
        if not non_empty_groups:
            # Bad labeling, skip from main eval
            continue
        best = max(
            (_prf(pred_set, gset) for gset in non_empty_groups),
            key=lambda m: m["f1"],
        )
        rec = {
            "sample_id": pred.sample_id,
            "label": label,
            "n_pred": len(pred_set),
            "n_gold_groups": len(non_empty_groups),
            "best_f1": best["f1"],
            "best_precision": best["precision"],
            "best_recall": best["recall"],
        }
        per_sample.append(rec)
        by_label.setdefault(label, []).append(rec)
        eval_pool.append(rec)

    n_eval = max(len(eval_pool), 1)
    macro = {
        "macro_f1": sum(r["best_f1"] for r in eval_pool) / n_eval,
        "macro_precision": sum(r["best_precision"] for r in eval_pool) / n_eval,
        "macro_recall": sum(r["best_recall"] for r in eval_pool) / n_eval,
        "n_samples": len(eval_pool),
    }

    by_label_out: dict[str, dict] = {}
    for label, rows in sorted(by_label.items()):
        nb = len(rows)
        by_label_out[label] = {
            "f1": sum(r["best_f1"] for r in rows) / nb,
            "precision": sum(r["best_precision"] for r in rows) / nb,
            "recall": sum(r["best_recall"] for r in rows) / nb,
            "n_samples": nb,
        }

    return {
        **macro,
        "by_label": by_label_out,
        "not_supported_zero_cite_rate": (
            not_supported_zero_cite / not_supported_total if not_supported_total else 0.0
        ),
        "not_supported_n": not_supported_total,
        "per_sample": per_sample,
    }
