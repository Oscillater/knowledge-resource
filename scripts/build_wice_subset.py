"""Build a stratified subset of WiCE for D&A benchmarking.

Default: 50 subclaim/dev samples preserving the natural label distribution
(supported/not_supported/partially_supported ≈ 55/26/18). Use --n 200 etc. to
scale up.

Download data first::

    mkdir -p data/wice
    curl -sL -o data/wice/subclaim_dev.jsonl \
      https://raw.githubusercontent.com/ryokamoi/wice/main/data/entailment_retrieval/subclaim/dev.jsonl

Usage::

    uv run python scripts/build_wice_subset.py \
        --wice-jsonl data/wice/subclaim_dev.jsonl \
        --split subclaim --n 50 --seed 17 \
        --out data/wice/wice_subclaim_dev50.jsonl
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from src.data.schema import dump_jsonl
from src.data.wice import load_wice, stratified_subset


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wice-jsonl", required=True, help="WiCE split JSONL file")
    p.add_argument("--split", default="subclaim", choices=("claim", "subclaim"))
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument(
        "--no-stratify",
        action="store_true",
        help="random sample without label stratification",
    )
    p.add_argument("--out", required=True)
    args = p.parse_args()

    samples = load_wice(args.wice_jsonl, split=args.split)
    print(f"loaded {len(samples)} WiCE samples from {args.wice_jsonl}", file=sys.stderr)

    if args.no_stratify:
        picked = stratified_subset(samples, args.n, seed=args.seed)
    else:
        # Natural WiCE dev distribution (rounded): 55/26/18
        quotas = {"supported": 0.55, "not_supported": 0.27, "partially_supported": 0.18}
        picked = stratified_subset(samples, args.n, seed=args.seed, label_quotas=quotas)

    labels = Counter(str(s.meta.get("wice_label", "")) for s in picked)
    print(f"picked {len(picked)} (seed={args.seed}) label split: {dict(labels)}", file=sys.stderr)

    # Quick recall sanity: avg gold sentences per supported/partially sample
    n_gold = sum(len(s.gold_citations) for s in picked)
    n_evd = sum(sum(len(d.chunks) for d in s.docs) for s in picked)
    print(
        f"  avg gold cites: {n_gold/max(len(picked),1):.1f}, "
        f"avg evidence sentences: {n_evd/max(len(picked),1):.0f}",
        file=sys.stderr,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_written = dump_jsonl(picked, out_path)
    print(f"wrote {n_written} samples → {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
