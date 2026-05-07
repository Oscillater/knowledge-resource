"""Run evaluation on a predictions JSONL.

Two scorers:

  * `prf`        — set-based citation P/R/F1 (legacy; needs `--gold` Sample JSONL
                   with `gold_citations`, plus `Prediction.predicted_citations`).
                   For hand-built fixtures only.
  * `llm-judge`  — official LongBench-Cite GPT-graded scorer. Predictions must
                   be in the official format (`statements: [{statement, citation:
                   [{cite, ...}]}]`). Self-contained — no `--gold` needed.

Usage:
    # legacy fixture path
    uv run python scripts/run_eval.py --scorer prf \\
        --predictions tests/fixtures/dummy_predictions.jsonl \\
        --gold        tests/fixtures/dummy_gold.jsonl \\
        --level atom --out results/dummy.json

    # LongBench-Cite path
    uv run python scripts/run_eval.py --scorer llm-judge \\
        --predictions results/lbc.preds.jsonl \\
        --out         results/lbc.score.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.schema import Prediction, Sample, load_jsonl


def _run_prf(args, preds, gold):
    from src.eval.legacy_prf import citation_prf, trust_classification_acc

    metrics = {
        "scorer": "prf",
        "level": args.level,
        "citation": citation_prf(preds, gold, level=args.level),
        "trust_classification": trust_classification_acc(preds, gold),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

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


def _run_llm_judge(args, preds):
    from src.eval.llm_judge import aggregate_by_dataset, score_longbench_cite

    per_sample: list[dict] = []
    for pred in preds:
        per_sample.append(score_longbench_cite(pred, judge_model=args.judge_model))

    agg = aggregate_by_dataset(per_sample)
    metrics = {
        "scorer": "llm-judge",
        "judge_model": args.judge_model,
        **agg,
        "per_sample": per_sample,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        from src.telemetry.token_tracker import get_tracker
        usage_path = out_path.with_suffix(".usage.txt")
        usage_path.write_text(get_tracker().format_summary(), encoding="utf-8")
        print(f"[ok] usage   → {usage_path}")
    except Exception:
        pass

    print(
        json.dumps(
            {k: v for k, v in metrics.items() if k != "per_sample"},
            ensure_ascii=False,
            indent=2,
        )
    )
    print(f"\n[ok] metrics → {out_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True)
    p.add_argument("--gold", default=None, help="Sample JSONL (required for --scorer prf)")
    p.add_argument("--scorer", choices=["prf", "llm-judge"], default="llm-judge")
    p.add_argument("--level", choices=["sentence", "atom"], default="sentence")
    p.add_argument("--judge-model", default=None, help="judge LLM (default: env JUDGE_MODEL)")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    preds: list[Prediction] = load_jsonl(args.predictions, Prediction)  # type: ignore[assignment]

    if args.scorer == "prf":
        if not args.gold:
            raise SystemExit("--gold is required for --scorer prf")
        gold: list[Sample] = load_jsonl(args.gold, Sample)  # type: ignore[assignment]
        _run_prf(args, preds, gold)
    else:
        _run_llm_judge(args, preds)


if __name__ == "__main__":
    main()
