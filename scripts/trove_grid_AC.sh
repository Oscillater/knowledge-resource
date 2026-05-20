#!/usr/bin/env bash
# TROVE D&A grid: sweep --w-sim and --min-sim with the "trove" relation preset.
set -euo pipefail
cd ~/work/knowledge-resource

DEBUG=results/_trove/dna50_api.debug.jsonl
JSD=results/_trove/dna50_arcjsd.jsd.jsonl
GOLD=data/trove/trove_en50.jsonl
OUTDIR=results/_trove

for ws in 0.30 0.40 0.50; do
  for minsim in 0.0 0.6 0.65 0.7; do
    tag="AC_ws${ws}_minsim${minsim}"
    uv run --no-sync python scripts/refuse_with_jsd.py \
      --debug "$DEBUG" --jsd "$JSD" --testset "$GOLD" \
      --out "$OUTDIR/dna50_${tag}.preds.jsonl" \
      --fusion simple --w-sim "$ws" --w-nli 0.40 --w-jsd 0.30 \
      --min-sim "$minsim" --threshold 0 --sig-to-relation trove \
      >/dev/null 2>&1
    uv run --no-sync python scripts/run_eval.py --scorer prf --with-relation \
      --predictions "$OUTDIR/dna50_${tag}.preds.jsonl" \
      --gold "$GOLD" \
      --out "$OUTDIR/dna50_${tag}.score.json" \
      >/dev/null 2>&1
    echo "  done: $tag"
  done
done
echo "[ok] grid complete"
