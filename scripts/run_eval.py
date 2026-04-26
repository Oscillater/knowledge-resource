"""Run evaluation on a predictions JSONL against a gold JSONL.

Usage:
    uv run python scripts/run_eval.py \\
        --predictions tests/fixtures/dummy_predictions.jsonl \\
        --gold        tests/fixtures/dummy_gold.jsonl \\
        --level atom \\
        --out results/dummy.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.schema import Prediction, Sample, load_jsonl
from src.eval.metrics import citation_prf, trust_classification_acc


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True)
    p.add_argument("--gold", required=True)
    p.add_argument("--level", choices=["sentence", "atom"], default="sentence")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    preds: list[Prediction] = load_jsonl(args.predictions, Prediction)  # type: ignore[assignment]
    gold: list[Sample] = load_jsonl(args.gold, Sample)  # type: ignore[assignment]

    metrics = {
        "level": args.level,
        "citation": citation_prf(preds, gold, level=args.level),
        "trust_classification": trust_classification_acc(preds, gold),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    # per-sample error list
    errs_path = out_path.with_name(out_path.stem + "_errors.jsonl")
    gold_by_id = {s.sample_id: s for s in gold}
    with errs_path.open("w", encoding="utf-8") as f:
        for pred in preds:
            g = gold_by_id.get(pred.sample_id)
            if g is None:
                continue
            pset: set[str] = set()
            for c in pred.predicted_citations:
                pset.update(c.chunk_ids)
            gset: set[str] = set()
            for c in g.gold_citations:
                gset.update(c.chunk_ids)
            if pset != gset:
                f.write(
                    json.dumps(
                        {
                            "sample_id": pred.sample_id,
                            "predicted": sorted(pset),
                            "gold": sorted(gset),
                            "missing": sorted(gset - pset),
                            "spurious": sorted(pset - gset),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"\n[ok] metrics → {out_path}")
    print(f"[ok] errors  → {errs_path}")


if __name__ == "__main__":
    main()
