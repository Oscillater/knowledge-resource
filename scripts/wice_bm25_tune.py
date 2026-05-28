"""Reproduce WiCE paper's BM25 baseline (Table 4, subclaim F1=0.132).

Protocol from WiCE §sentence-retrieval (Kamoi et al., EMNLP 2023):
  - Each (claim, evidence_sentence) pair gets a BM25 score.
  - Predict all sentences with score > τ as supporting.
  - τ tuned on dev set to maximize per-claim max-over-equivalent-gold-groups F1.
  - Reports F1/P/R at best τ.

This script bypasses `Pipeline` (which forces top-K selection) and uses the
existing `BM25Sim.score_batch` + `score_wice` scorer directly to apply the
threshold-based protocol.

Usage:
    uv run python scripts/wice_bm25_tune.py \\
        --wice-jsonl data/wice/subclaim_dev.jsonl \\
        --split subclaim \\
        --out results/_wice/bm25_full949_tuned.score.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from src.attribution.signals.sim import BM25Sim
from src.data.schema import Citation, Prediction, Sample, load_jsonl
from src.data.wice import load_wice
from src.eval.wice_scorer import score_wice


def _load_samples_any(path: str | Path, split: str) -> list:
    """Load either raw WiCE JSONL (via parse_wice_row) or a Sample dump
    produced by build_wice_subset.py."""
    with Path(path).open("r", encoding="utf-8") as f:
        first = json.loads(f.readline())
    if "claim" in first and "evidence" in first:
        return load_wice(path, split=split)
    # else assume Sample dump
    return load_jsonl(path, Sample)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wice-jsonl", required=True, help="WiCE split JSONL")
    p.add_argument("--split", default="subclaim", choices=("claim", "subclaim"))
    p.add_argument("--tau-steps", type=int, default=100,
                   help="number of τ values to sweep across [0,1]")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    samples = _load_samples_any(args.wice_jsonl, args.split)
    print(f"loaded {len(samples)} samples from {args.wice_jsonl}", file=sys.stderr)

    bm25 = BM25Sim()

    # Step 1: compute all per-(sample) BM25 scores once
    # `score_batch([claim], evidences)` → ndarray shape (1, n_sent), row-normalized to [0, 1]
    score_lists: list[np.ndarray] = []
    for i, s in enumerate(samples):
        evs = [ch.text for d in s.docs for ch in d.chunks]
        if not evs:
            score_lists.append(np.zeros(0, dtype=np.float32))
            continue
        mat = bm25.score_batch([s.answer], evs)
        score_lists.append(np.asarray(mat[0], dtype=np.float32))
        if (i + 1) % 100 == 0:
            print(f"  scored {i + 1}/{len(samples)}", file=sys.stderr)
    print(f"BM25 scoring done for {len(samples)} samples", file=sys.stderr)

    # Step 2: sweep τ ∈ [0, 1] and find F1-max
    best = {
        "tau": 0.0, "macro_f1": -1.0, "macro_precision": 0.0, "macro_recall": 0.0,
        "by_label": {}, "not_supported_zero_cite_rate": 0.0, "n_samples": 0,
    }
    sweep: list[dict] = []
    taus = np.linspace(0.0, 1.0, args.tau_steps + 1)
    for tau in taus:
        tau_f = float(tau)
        preds: list[Prediction] = []
        for s, scores in zip(samples, score_lists):
            picked_idx = np.where(scores > tau_f)[0].tolist()
            cites = [Citation(chunk_ids=[f"wice::sent::{i}"]) for i in picked_idx]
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
        "method": "BM25 (τ-tuned)",
        "protocol": "predict all sentences with BM25 score > τ; τ swept ∈ [0,1] for max F1",
        "split": args.split,
        "n_samples_total": len(samples),
        "tau_steps": args.tau_steps,
        "best": best,
        "sweep": sweep,
        "paper_anchor": {
            "F1": 0.132, "P": 0.078, "R": 0.967,
            "note": "WiCE Table 4 subclaim, full 3500 dev (paper's BM25 baseline)",
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[ok] best τ={best['tau']:.3f} → "
        f"F1={best['macro_f1']:.4f} P={best['macro_precision']:.4f} R={best['macro_recall']:.4f} "
        f"(paper anchor F1=0.132)",
        file=sys.stderr,
    )
    print(f"[ok] wrote {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
