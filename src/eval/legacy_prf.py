"""Legacy chunk-set PRF scorer (pre-LongBench-Cite reproduction).

Used only by hand-built fixtures (`tests/fixtures/dummy_*.jsonl`) that carry
explicit `Sample.gold_citations` and `Prediction.predicted_citations`.

The official LongBench-Cite path is `src/eval/llm_judge.py` and consumes the
self-contained `Prediction.statements` schema instead.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable, Literal

from src.data.schema import Citation, Prediction, Sample

Level = Literal["sentence", "atom"]


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f}


def _flatten_chunks(citations: Iterable[Citation]) -> set[str]:
    out: set[str] = set()
    for c in citations:
        out.update(c.chunk_ids)
    return out


def _by_atom(citations: Iterable[Citation]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = defaultdict(set)
    for c in citations:
        if c.atom_id is None:
            continue
        out[c.atom_id].update(c.chunk_ids)
    return out


def citation_prf(
    predictions: list[Prediction],
    gold: list[Sample],
    level: Level = "sentence",
) -> dict[str, float]:
    gold_by_id = {s.sample_id: s for s in gold}

    if level == "sentence":
        tp = fp = fn = 0
        for pred in predictions:
            g = gold_by_id.get(pred.sample_id)
            if g is None:
                fp += len(_flatten_chunks(pred.predicted_citations))
                continue
            pset = _flatten_chunks(pred.predicted_citations)
            gset = _flatten_chunks(g.gold_citations)
            tp += len(pset & gset)
            fp += len(pset - gset)
            fn += len(gset - pset)
        return _prf(tp, fp, fn) | {"n_samples": float(len(predictions))}

    f1s: list[float] = []
    ps: list[float] = []
    rs: list[float] = []
    for pred in predictions:
        g = gold_by_id.get(pred.sample_id)
        if g is None:
            continue
        p_atoms = _by_atom(pred.predicted_citations)
        g_atoms = _by_atom(g.gold_citations)
        all_atoms = set(p_atoms) | set(g_atoms)
        for aid in all_atoms:
            ps_set = p_atoms.get(aid, set())
            gs_set = g_atoms.get(aid, set())
            tp = len(ps_set & gs_set)
            fp = len(ps_set - gs_set)
            fn = len(gs_set - ps_set)
            m = _prf(tp, fp, fn)
            ps.append(m["precision"])
            rs.append(m["recall"])
            f1s.append(m["f1"])
    n = len(f1s) or 1
    return {
        "precision": sum(ps) / n,
        "recall": sum(rs) / n,
        "f1": sum(f1s) / n,
        "n_atoms": float(len(f1s)),
    }


def citation_prf_full(
    predictions: list[Prediction],
    gold: list[Sample],
    bucket_key: str = "difficulty",
) -> dict[str, Any]:
    """Sentence-level PRF with three aggregation lenses + per-sample dump.

    Returns ``{"corpus_micro", "sample_macro", "by_bucket", "per_sample"}``.

    - ``corpus_micro`` is the legacy aggregation: TP/FP/FN accumulated across
      all samples, then a single P/R/F1 derived globally. Long samples
      (many gold cites) dominate.
    - ``sample_macro`` averages per-sample F1 (each sample one vote).
    - ``by_bucket`` partitions per_sample by ``gold.meta[bucket_key]`` and
      reports sample-macro per bucket. Samples without that key fall into
      bucket ``"default"``.
    """
    gold_by_id = {s.sample_id: s for s in gold}
    tp = fp = fn = 0
    per_sample: list[dict[str, Any]] = []
    for pred in predictions:
        g = gold_by_id.get(pred.sample_id)
        if g is None:
            continue
        pset = _flatten_chunks(pred.predicted_citations)
        gset = _flatten_chunks(g.gold_citations)
        s_tp = len(pset & gset)
        s_fp = len(pset - gset)
        s_fn = len(gset - pset)
        tp += s_tp
        fp += s_fp
        fn += s_fn
        m = _prf(s_tp, s_fp, s_fn)
        bucket = str(g.meta.get(bucket_key, "default"))
        per_sample.append({"sample_id": pred.sample_id, "bucket": bucket, **m})

    micro = _prf(tp, fp, fn) | {
        "n_samples": len(per_sample),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }
    n = max(len(per_sample), 1)
    macro = {
        "precision": sum(x["precision"] for x in per_sample) / n,
        "recall": sum(x["recall"] for x in per_sample) / n,
        "f1": sum(x["f1"] for x in per_sample) / n,
        "n_samples": len(per_sample),
    }
    buckets: dict[str, dict[str, float]] = {}
    for b in sorted({x["bucket"] for x in per_sample}):
        rows = [x for x in per_sample if x["bucket"] == b]
        nb = len(rows)
        buckets[b] = {
            "precision": sum(x["precision"] for x in rows) / nb,
            "recall": sum(x["recall"] for x in rows) / nb,
            "f1": sum(x["f1"] for x in rows) / nb,
            "n_samples": nb,
        }
    return {
        "corpus_micro": micro,
        "sample_macro": macro,
        "by_bucket": buckets,
        "per_sample": per_sample,
    }


def paired_bootstrap_f1(
    pred_f1s: list[float],
    base_f1s: list[float],
    iters: int = 5000,
    seed: int = 17,
) -> dict[str, float]:
    """Paired bootstrap CI on Δ = mean(pred) − mean(base).

    Both lists must be aligned by sample. Returns ``delta_mean``, 95% CI,
    and ``p_gt_0`` = fraction of bootstrap resamples where Δ > 0.
    """
    import numpy as np

    a = np.asarray(pred_f1s, dtype=float)
    b = np.asarray(base_f1s, dtype=float)
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} vs {len(b)}")
    n = len(a)
    if n == 0:
        return {"delta_mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0,
                "p_gt_0": 0.0, "n_samples": 0, "iters": 0}
    rng = np.random.default_rng(seed)
    deltas = np.empty(iters)
    for i in range(iters):
        idx = rng.integers(0, n, size=n)
        deltas[i] = a[idx].mean() - b[idx].mean()
    return {
        "delta_mean": float(a.mean() - b.mean()),
        "ci_lo": float(np.percentile(deltas, 2.5)),
        "ci_hi": float(np.percentile(deltas, 97.5)),
        "p_gt_0": float((deltas > 0).mean()),
        "n_samples": n,
        "iters": iters,
    }


def _chunk_relation_map(citations: Iterable[Citation]) -> dict[str, str]:
    """Flatten Citations into ``{chunk_id: relation}``.

    When the same chunk_id appears with different relations, the *first*
    occurrence wins (callers should not produce conflicting predictions).
    """
    out: dict[str, str] = {}
    for c in citations:
        for cid in c.chunk_ids:
            if cid not in out:
                out[cid] = c.relation
    return out


def citation_prf_with_relation(
    predictions: list[Prediction],
    gold: list[Sample],
) -> dict[str, Any]:
    """TROVE-style 13-metric scorer (Track + Relation, Macro + Micro).

    Output keys match TROVE's ``metrics.py`` (``macro_track_{p,r,f1}``,
    ``macro_relation_{p,r,f1}``, ``micro_track_{p,r,f1}``,
    ``micro_relation_{p,r,f1}``, ``avg_f1``) plus a ``confusion_matrix``
    over predicted vs gold relation labels on correctly-tracked chunks.

    * **Track** counts a chunk_id as correct if both pred and gold cite it,
      regardless of relation.
    * **Relation** counts a chunk_id as correct only if pred and gold agree
      on both the chunk_id and the relation label.
    * Macro averages per-sample P/R; micro pools TP/FP/FN across all samples.
    * Predictions whose ``sample_id`` is not in ``gold`` are skipped.
    """
    gold_by_id = {s.sample_id: s for s in gold}
    macro_t_p: list[float] = []
    macro_t_r: list[float] = []
    macro_r_p: list[float] = []
    macro_r_r: list[float] = []
    tp_t = fp_t = fn_t = 0
    tp_r = 0

    relation_labels = ("quotation", "compression", "inference")
    confusion: dict[str, dict[str, int]] = {
        gl: {pl: 0 for pl in relation_labels} for gl in relation_labels
    }

    n_aligned = 0
    for pred in predictions:
        g = gold_by_id.get(pred.sample_id)
        if g is None:
            continue
        n_aligned += 1
        gold_map = _chunk_relation_map(g.gold_citations)
        pred_map = _chunk_relation_map(pred.predicted_citations)
        common = set(pred_map) & set(gold_map)
        c_track = len(common)
        c_rel = sum(1 for k in common if pred_map[k] == gold_map[k])
        n_pred = len(pred_map)
        n_gold = len(gold_map)

        macro_t_p.append(c_track / n_pred if n_pred else 0.0)
        macro_t_r.append(c_track / n_gold if n_gold else 0.0)
        macro_r_p.append(c_rel / n_pred if n_pred else 0.0)
        macro_r_r.append(c_rel / n_gold if n_gold else 0.0)

        tp_t += c_track
        fp_t += max(n_pred - c_track, 0)
        fn_t += max(n_gold - c_track, 0)
        tp_r += c_rel

        # Per-(gold, pred) relation tally on tracked chunks.
        for cid in common:
            gl = gold_map[cid]
            pl = pred_map[cid]
            if gl in confusion and pl in confusion[gl]:
                confusion[gl][pl] += 1

    n = max(n_aligned, 1)
    out: dict[str, Any] = {
        "macro_track_p": sum(macro_t_p) / n,
        "macro_track_r": sum(macro_t_r) / n,
        "macro_relation_p": sum(macro_r_p) / n,
        "macro_relation_r": sum(macro_r_r) / n,
        "micro_track_p": tp_t / (tp_t + fp_t) if (tp_t + fp_t) else 0.0,
        "micro_track_r": tp_t / (tp_t + fn_t) if (tp_t + fn_t) else 0.0,
        "micro_relation_p": tp_r / (tp_t + fp_t) if (tp_t + fp_t) else 0.0,
        "micro_relation_r": tp_r / (tp_t + fn_t) if (tp_t + fn_t) else 0.0,
    }
    for k in ("macro_track", "macro_relation", "micro_track", "micro_relation"):
        p_v, r_v = out[f"{k}_p"], out[f"{k}_r"]
        out[f"{k}_f1"] = 2 * p_v * r_v / (p_v + r_v) if (p_v + r_v) else 0.0
    out["avg_f1"] = (
        out["macro_track_f1"]
        + out["macro_relation_f1"]
        + out["micro_track_f1"]
        + out["micro_relation_f1"]
    ) / 4
    out["n_samples"] = n_aligned
    out["confusion_matrix"] = confusion
    return out


def trust_classification_acc(
    predictions: list[Prediction],
    gold: list[Sample],
    strong_th: float = 0.7,
    weak_th: float = 0.4,
) -> dict[str, float]:
    gold_by_id = {s.sample_id: s for s in gold}
    correct = 0
    total = 0
    for pred in predictions:
        g = gold_by_id.get(pred.sample_id)
        if g is None:
            continue
        total += 1
        conf = pred.scores.get("confidence", 0.0)
        pred_bucket = (
            "strong" if conf >= strong_th else "weak" if conf >= weak_th else "unsupported"
        )
        pset = _flatten_chunks(pred.predicted_citations)
        gset = _flatten_chunks(g.gold_citations)
        if not gset:
            gold_bucket = "unsupported"
        elif pset >= gset:
            gold_bucket = "strong"
        elif pset & gset:
            gold_bucket = "weak"
        else:
            gold_bucket = "unsupported"
        if pred_bucket == gold_bucket:
            correct += 1
    return {"accuracy": correct / total if total else 0.0, "n": float(total)}
