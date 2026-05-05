"""Stream the first N records of zai-org/LongCite-45k via HF mirror.

Avoids the 14GB full download. Requires HF_ENDPOINT=https://hf-mirror.com.

Usage::

    uv run python scripts/fetch_longcite_first.py --n 1 \
        --out data/longbench_cite/longcite_first.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.longbench_cite import parse_longcite_45k_record
from src.data.schema import dump_jsonl


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--out", required=True)
    p.add_argument("--repo", default="zai-org/LongCite-45k")
    args = p.parse_args()

    from datasets import load_dataset

    ds = load_dataset(args.repo, split="train", streaming=True)
    samples = []
    raw_dump = []
    for i, row in enumerate(ds):
        if i >= args.n:
            break
        raw_dump.append(dict(row))
        samples.append(parse_longcite_45k_record(dict(row), sample_id=f"lc{i}"))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    n = dump_jsonl(samples, args.out)
    print(f"wrote {n} parsed samples → {args.out}")

    raw_path = Path(args.out).with_suffix(".raw.jsonl")
    with raw_path.open("w", encoding="utf-8") as f:
        for r in raw_dump:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"raw rows also dumped → {raw_path}")

    for s in samples:
        n_chunks = sum(len(d.chunks) for d in s.docs)
        print(
            f"  {s.sample_id}  q_len={len(s.question)}  "
            f"answer_len={len(s.answer)}  chunks={n_chunks}  "
            f"gold_cits={len(s.gold_citations)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
