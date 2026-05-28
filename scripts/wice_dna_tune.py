"""τ-tune D&A fusion scores on WiCE.

Reads the D&A pipeline's debug JSONL (sim/nli/jsd per atom-cand pair) and
sweeps a threshold τ over per-claim fusion scores to find the max-F1
operating point. Mirrors `wice_bm25_tune.py` but uses D&A fusion instead
of raw BM25.

Aggregation per (claim, candidate sentence):
  fusion_per_cand = max over atoms of (per-atom fusion score)

Then for each τ ∈ [0, 1]:
  predict = {cand : fusion_per_cand[cand] > τ}
  score with `score_wice` (max-over-equivalent-gold-groups F1)

Usage:
    uv run python scripts/wice_dna_tune.py \\
        --debug results/_wice/dna51_api.debug.jsonl \\
        --gold data/wice/wice_subclaim_dev50.jsonl \\
        --out results/_wice/dna51_tuned.score.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from src.data.schema import Citation, Prediction, Sample, load_jsonl
from src.eval.wice_scorer import score_wice


def _load_jsonl(p: str | Path) -> list[dict]:
    return [json.loads(l) for l in Path(p).open("r", encoding="utf-8") if l.strip()]


def _fusion_per_candidate(debug_rows: list[dict], sample_ids: set[str]) -> dict[str, dict[int, float]]:
    """For each sample, aggregate per-(atom, c_idx) fusion → per c_idx by max.

    Returns ``{sample_id: {c_idx: max_fusion}}``.
    """
    out: dict[str, dict[int, float]] = {sid: {} for sid in sample_ids}
    for row in debug_rows:
        sid = row.get("sample_id")
        if sid not in out:
            continue
        for atom_log in row.get("topk_per_atom", []) or []:
            for cand in atom_log.get("candidates", []):
                c_idx = int(cand["c_idx"])
                f = float(cand.get("fusion", 0.0))
                if f > out[sid].get(c_idx, -1.0):
                    out[sid][c_idx] = f
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--debug", required=True, help="D&A debug JSONL from pipeline run")
    p.add_argument("--gold", required=True, help="WiCE Sample JSONL")
    p.add_argument("--tau-steps", type=int, default=100)
    p.add_argument("--chunk-id-prefix", default="wice::sent::",
                   help="prefix for generated chunk_ids (matches sample.docs[*].chunks)")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    samples = load_jsonl(args.gold, Sample)
    debug_rows = _load_jsonl(args.debug)
    print(f"loaded {len(samples)} samples + {len(debug_rows)} debug rows", file=sys.stderr)

    sample_ids = {s.sample_id for s in samples}
    fusion_map = _fusion_per_candidate(debug_rows, sample_ids)

    # Sanity: how many samples have at least one fusion score?
    n_covered = sum(1 for sid in sample_ids if fusion_map.get(sid))
    print(f"fusion scores cover {n_covered}/{len(samples)} samples", file=sys.stderr)

    best = {"tau": 0.0, "macro_f1": -1.0, "macro_precision": 0.0, "macro_recall": 0.0,
            "by_label": {}, "not_supported_zero_cite_rate": 0.0, "n_samples": 0}
    sweep: list[dict] = []
    taus = np.linspace(0.0, 1.0, args.tau_steps + 1)
    for tau in taus:
        tau_f = float(tau)
        preds: list[Prediction] = []
        for s in samples:
            scores = fusion_map.get(s.sample_id, {})
            picked = [c_idx for c_idx, f in scores.items() if f > tau_f]
            cites = [Citation(chunk_ids=[f"{args.chunk_id_prefix}{c}"]) for c in picked]
            preds.append(Prediction(sample_id=s.sample_id, predicted_citations=cites))
        result = score_wice(preds, samples)
        sweep.append({
            "tau": tau_f,
            "macro_f1": result["macro_f1"],
            "macro_precision": result["macro_precision"],
            "macro_recall": result["macro_recall"],
            "not_supported_zero_cite_rate": result["not_supported_zero_cite_rate"],
        })
        if result["macro_f1"] > best["macro_f1"]:
            best = {
                "tau": tau_f,
                "macro_f1": result["macro_f1"],
                "macro_precision": result["macro_precision"],
                "macro_recall": result["macro_recall"],
                "by_label": result["by_label"],
                "not_supported_zero_cite_rate": result["not_supported_zero_cite_rate"],
                "n_samples": result["n_samples"],
            }

    out = {
        "method": "D&A NoJSD (fusion τ-tuned)",
        "protocol": "fusion_per_cand = max over atoms; predict cand with fusion > τ; τ sweep ∈ [0,1]",
        "n_samples_total": len(samples),
        "n_samples_covered_by_debug": n_covered,
        "tau_steps": args.tau_steps,
        "best": best,
        "sweep": sweep,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[ok] best τ={best['tau']:.3f} → F1={best['macro_f1']:.4f} "
        f"P={best['macro_precision']:.4f} R={best['macro_recall']:.4f}",
        file=sys.stderr,
    )
    print(f"[ok] wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
