#!/usr/bin/env bash
# Round 2: push sim higher, also try NoJSD with trove preset (no ARC-JSD signal,
# pure sim+nli, but with the empirically inverted relation labels).
set -euo pipefail
cd ~/work/knowledge-resource

DEBUG=results/_trove/dna50_api.debug.jsonl
JSD=results/_trove/dna50_arcjsd.jsd.jsonl
GOLD=data/trove/trove_en50.jsonl
OUTDIR=results/_trove

# Higher sim weights: should push Track up while keeping ARC-JSD's relation signal.
for ws in 0.55 0.60 0.65 0.70; do
  for wj in 0.20 0.30; do
    wn=$(uv run --no-sync python -c "print(round(1.0 - $ws - $wj, 2))")
    tag="AC2_ws${ws}_wn${wn}_wj${wj}"
    uv run --no-sync python scripts/refuse_with_jsd.py \
      --debug "$DEBUG" --jsd "$JSD" --testset "$GOLD" \
      --out "$OUTDIR/dna50_${tag}.preds.jsonl" \
      --fusion simple --w-sim "$ws" --w-nli "$wn" --w-jsd "$wj" \
      --min-sim 0.0 --threshold 0 --sig-to-relation trove \
      >/dev/null 2>&1
    uv run --no-sync python scripts/run_eval.py --scorer prf --with-relation \
      --predictions "$OUTDIR/dna50_${tag}.preds.jsonl" \
      --gold "$GOLD" \
      --out "$OUTDIR/dna50_${tag}.score.json" \
      >/dev/null 2>&1
    echo "  done: $tag"
  done
done

# NoJSD with trove preset: pure sim+nli ranking, but inverted relation labels
# (i.e. high-sim cites get tagged as 'inference', high-nli as 'compression').
for ws in 0.40 0.50 0.60; do
  wn=$(uv run --no-sync python -c "print(round(1.0 - $ws, 2))")
  tag="AC2_NoJSD_ws${ws}_wn${wn}"
  uv run --no-sync python scripts/refuse_with_jsd.py \
    --debug "$DEBUG" --jsd "$JSD" --testset "$GOLD" \
    --out "$OUTDIR/dna50_${tag}.preds.jsonl" \
    --fusion simple --w-sim "$ws" --w-nli "$wn" --w-jsd 0.0 \
    --min-sim 0.0 --threshold 0 --sig-to-relation trove \
    >/dev/null 2>&1
  uv run --no-sync python scripts/run_eval.py --scorer prf --with-relation \
    --predictions "$OUTDIR/dna50_${tag}.preds.jsonl" \
    --gold "$GOLD" \
    --out "$OUTDIR/dna50_${tag}.score.json" \
    >/dev/null 2>&1
  echo "  done: $tag"
done
echo "[ok] grid complete"
