"""Build a stratified-random subset of TROVE eval data for D&A benchmarking.

Default: pull 50 English samples from `Part4_evaluation_data/` (covers all 6 EN
tasks via random sampling, seed=17). Writes one `Sample` per line as JSONL,
ready for `scripts/run_pipeline.py --samples ...`.

Usage::

    uv run python scripts/build_trove_subset.py \\
        --trove-dir data/trove/Part4_evaluation_data \\
        --n 50 --seed 17 --languages en \\
        --out data/trove/trove_en50.jsonl

After downloading the TROVE bundle from Google Drive
(https://drive.google.com/file/d/1bbTpKgwZXePRYCoIcbvsVccNErQfisLt/view), unzip
and point ``--trove-dir`` at the resulting ``Part4_evaluation_data/`` folder.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

from src.data.schema import dump_jsonl
from src.data.trove import load_trove


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--trove-dir",
        required=True,
        help="Directory containing {single,multi}_{en,zh}_files.jsonl",
    )
    p.add_argument(
        "--languages",
        nargs="+",
        default=["en"],
        choices=["en", "zh"],
    )
    p.add_argument(
        "--doc-kinds",
        nargs="+",
        default=["single", "multi"],
        choices=["single", "multi"],
    )
    p.add_argument("--n", type=int, default=50, help="number of samples to pull")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument(
        "--drop-empty",
        action="store_true",
        default=True,
        help="skip samples with empty gold_citations or no candidate sentences",
    )
    p.add_argument("--out", required=True, help="Sample JSONL output path")
    args = p.parse_args()

    samples = load_trove(args.trove_dir, languages=args.languages, doc_kinds=args.doc_kinds)
    print(f"loaded {len(samples)} TROVE samples from {args.trove_dir}", file=sys.stderr)
    if args.drop_empty:
        before = len(samples)
        samples = [s for s in samples if s.gold_citations and s.docs]
        if len(samples) < before:
            print(f"dropped {before - len(samples)} empty samples", file=sys.stderr)

    if not samples:
        print("no samples loaded — check --trove-dir", file=sys.stderr)
        return 1

    rng = random.Random(args.seed)
    rng.shuffle(samples)
    picked = samples[: args.n]

    # Provenance / sanity report
    counts: Counter = Counter()
    for s in picked:
        kind = str(s.meta.get("doc_kind", "?"))
        lang = str(s.meta.get("language", "?"))
        counts[(kind, lang)] += 1
    print(
        f"picked {len(picked)} samples (seed={args.seed}) split: "
        + ", ".join(f"{k[0]}-{k[1]}={v}" for k, v in sorted(counts.items())),
        file=sys.stderr,
    )

    # Gold relation distribution — useful for confirming Inference coverage.
    rel_counts: Counter = Counter(
        c.relation for s in picked for c in s.gold_citations
    )
    print(f"gold relation distribution: {dict(rel_counts)}", file=sys.stderr)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = dump_jsonl(picked, out_path)
    print(f"wrote {n} samples → {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
