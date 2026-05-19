"""Export our Prediction JSONL to TROVE's evaluation format.

The TROVE upstream scorer (``metrics.py`` in ZNLP/TROVE) expects rows shaped
like::

    {
      "id":                   "<sample_id>",
      "global_res_json":      {"<doc>-<sent>": "Quotation"|"Compression"|"Inference"|"Negation"},
      "ground_truth_global":  {"<doc>-<sent>": "Quotation"|...},
      "local_res_json":       {"<local_id>": "..."},
      "ground_truth_local":   {...}
    }

This script reads our internal Sample + Prediction JSONLs, joins them by
``sample_id``, and writes the upstream-compatible format. Use it to
sanity-check our 13-metric scorer against the official TROVE one (numbers
should agree within float noise).

Usage::

    uv run python scripts/export_to_trove_format.py \\
        --preds results/_trove/dna_full.preds.jsonl \\
        --gold  data/trove/trove_en50.jsonl \\
        --out   results/_trove/dna_full_trove_format.jsonl

Then in a TROVE clone::

    python metrics.py  # compare against our run_eval.py --with-relation
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.data.schema import Prediction, Sample, load_jsonl

# Internal Relation literal → TROVE label (inverse of src/data/trove._RELATION_MAP).
_RELATION_OUT: dict[str, str] = {
    "quotation": "Quotation",
    "compression": "Compression",
    "inference": "Inference",
}


def _strip_prefix(chunk_id: str) -> str | None:
    """`trove::0-3` → `0-3`. Returns None for non-TROVE chunk ids."""
    if chunk_id.startswith("trove::"):
        return chunk_id.split("::", 1)[1]
    return None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preds", required=True, help="our Prediction JSONL")
    p.add_argument("--gold", required=True, help="TROVE Sample JSONL (carries ground_truth)")
    p.add_argument("--out", required=True, help="TROVE-format output JSONL")
    args = p.parse_args()

    preds: list[Prediction] = load_jsonl(args.preds, Prediction)  # type: ignore[assignment]
    gold: list[Sample] = load_jsonl(args.gold, Sample)  # type: ignore[assignment]
    gold_by_id = {s.sample_id: s for s in gold}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_written = 0
    n_skipped_unaligned = 0
    n_skipped_bad_id = 0
    with out_path.open("w", encoding="utf-8") as f:
        for pred in preds:
            g = gold_by_id.get(pred.sample_id)
            if g is None:
                n_skipped_unaligned += 1
                continue

            # ground_truth_global: gold's chunk_ids → TROVE label
            gt_global: dict[str, str] = {}
            for c in g.gold_citations:
                for cid in c.chunk_ids:
                    key = _strip_prefix(cid)
                    if key is None:
                        n_skipped_bad_id += 1
                        continue
                    gt_global[key] = _RELATION_OUT.get(c.relation, "Quotation")

            # global_res_json: our predictions → TROVE label
            global_res: dict[str, str] = {}
            for c in pred.predicted_citations:
                for cid in c.chunk_ids:
                    key = _strip_prefix(cid)
                    if key is None:
                        n_skipped_bad_id += 1
                        continue
                    # Keep the first relation if a chunk is predicted twice.
                    global_res.setdefault(key, _RELATION_OUT.get(c.relation, "Quotation"))

            row = {
                "id": pred.sample_id,
                "global_res_json": global_res,
                "ground_truth_global": gt_global,
                # TROVE also reads local_res_json / ground_truth_local; we don't
                # have a local index, so we leave them empty. The upstream
                # evaluate() falls back to global when local is missing.
                "local_res_json": {},
                "ground_truth_local": {},
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_written += 1

    print(f"[ok] wrote {n_written} rows → {out_path}", file=sys.stderr)
    if n_skipped_unaligned:
        print(f"  warn: {n_skipped_unaligned} predictions had no matching gold", file=sys.stderr)
    if n_skipped_bad_id:
        print(
            f"  warn: {n_skipped_bad_id} chunk_ids lacked the 'trove::' prefix "
            "(predictions probably weren't generated on a TROVE sample set)",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
