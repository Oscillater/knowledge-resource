#!/usr/bin/env bash
# Re-score every paraphrase v2 prediction file with the unified PRF scorer
# (corpus-micro + sample-macro + by-bucket + paired bootstrap vs post-LCS).
#
# Output: results/_unified/{paraphrase58,ablation}_<method>.score.json
# Run from repo root:
#     bash scripts/rescore_all.sh
set -euo pipefail

OUT=results/_unified
mkdir -p "$OUT"

GOLD=data/paraphrase_v2/lbc_paraphrase_58.jsonl
BASE=results/paraphrase58_postlcs.preds.jsonl

if [[ ! -f "$GOLD" ]]; then
  echo "[err] gold missing: $GOLD" >&2
  exit 1
fi
if [[ ! -f "$BASE" ]]; then
  echo "[err] baseline missing: $BASE" >&2
  exit 1
fi

# Paraphrase v2 main five-way
for METHOD in bm25 bge postlcs dna dna_full; do
  IN=results/paraphrase58_${METHOD}.preds.jsonl
  if [[ ! -f "$IN" ]]; then
    echo "[skip] $METHOD: $IN missing"
    continue
  fi
  echo "=== paraphrase58_${METHOD} ==="
  uv run --no-sync python scripts/run_eval.py --scorer prf \
    --predictions "$IN" --gold "$GOLD" \
    --baseline-preds "$BASE" \
    --out "$OUT/paraphrase58_${METHOD}.score.json" >/dev/null
done

# Signal ablation (A0-A4 + jsd-only / sim-only)
for METHOD in A0-DnA-Full A0-DnA-NoJSD A1-no-NLI A2-no-Sim A3-NLI-only A4-fixed-equal jsd-only sim-only; do
  IN=results/_ablation/${METHOD}.preds.jsonl
  if [[ ! -f "$IN" ]]; then
    echo "[skip] ablation ${METHOD}: $IN missing"
    continue
  fi
  echo "=== ablation_${METHOD} ==="
  uv run --no-sync python scripts/run_eval.py --scorer prf \
    --predictions "$IN" --gold "$GOLD" \
    --baseline-preds "$BASE" \
    --out "$OUT/ablation_${METHOD}.score.json" >/dev/null
done

echo
echo "[ok] unified scores written to $OUT"
