"""Legacy chunk-set PRF scorer (pre-LongBench-Cite reproduction).

Used only by hand-built fixtures (`tests/fixtures/dummy_*.jsonl`) that carry
explicit `Sample.gold_citations` and `Prediction.predicted_citations`.

The official LongBench-Cite path is `src/eval/llm_judge.py` and consumes the
self-contained `Prediction.statements` schema instead.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Literal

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
