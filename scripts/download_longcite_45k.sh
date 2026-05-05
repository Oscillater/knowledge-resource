#!/usr/bin/env bash
# Download zai-org/LongCite-45k on the GPU server (≈14 GB).
#
# Usage (on the server):
#   bash scripts/download_longcite_45k.sh [out_dir]
#
# Defaults to ~/work/data/longcite_45k, matching the ENV.md path convention.
# Uses hf-mirror.com because direct huggingface.co is firewalled.
set -euo pipefail

OUT_DIR="${1:-$HOME/work/data/longcite_45k}"
mkdir -p "$OUT_DIR"

URL="https://hf-mirror.com/datasets/zai-org/LongCite-45k/resolve/main/long.jsonl"
DST="$OUT_DIR/long.jsonl"

echo "→ downloading $URL"
echo "→ to $DST"
# -C - resumes a partial download; --retry covers transient mirror flakes.
curl -L --fail --retry 5 --retry-delay 5 -C - -o "$DST" "$URL"

echo "✓ done. file size:"
ls -lh "$DST"
echo
echo "Quick smoke-parse (first 5 records):"
python -c "
from src.data.longbench_cite import load_longcite_45k
samples = load_longcite_45k('$DST', limit=5)
for s in samples:
    print(f'  {s.sample_id}  question_len={len(s.question)}  chunks={len(s.docs[0].chunks)}  citations={len(s.gold_citations)}')
"
