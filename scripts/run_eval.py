"""Run evaluation on a predictions JSONL.

Three scorers:

  * `prf`        — set-based citation P/R/F1 (legacy; needs `--gold` Sample JSONL
                   with `gold_citations`, plus `Prediction.predicted_citations`).
                   For hand-built fixtures only.
  * `llm-judge`  — official LongBench-Cite GPT-graded scorer. Predictions must
                   be in the official format (`statements: [{statement, citation:
                   [{cite, ...}]}]`). Self-contained — no `--gold` needed.
  * `minicheck`  — local MiniCheck-FlanT5-Large fact-verifier (770M, fits 4090).
                   Same input/output schema as `llm-judge`. No API. Strict by
                   default for uncited statements; tune via `--uncited-strategy`.

Usage:
    # legacy fixture path
    uv run python scripts/run_eval.py --scorer prf \\
        --predictions tests/fixtures/dummy_predictions.jsonl \\
        --gold        tests/fixtures/dummy_gold.jsonl \\
        --level atom --out results/dummy.json

    # LongBench-Cite (GPT-4o judge, API)
    uv run python scripts/run_eval.py --scorer llm-judge \\
        --predictions results/lbc.preds.jsonl \\
        --out         results/lbc.score.json

    # LongBench-Cite (local MiniCheck judge, no API)
    uv run python scripts/run_eval.py --scorer minicheck \\
        --predictions results/lbc.preds.jsonl \\
        --out         results/lbc.score.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.schema import Prediction, Sample, load_jsonl


def _run_prf(args, preds, gold):
    from src.eval.legacy_prf import (
        citation_prf,
        citation_prf_full,
        citation_prf_with_relation,
        paired_bootstrap_f1,
        trust_classification_acc,
    )

    if args.level == "atom":
        # Atom-level path stays on the original macro-per-atom scorer; bucket
        # / bootstrap features only apply to sentence-level set PRF.
        citation_block = citation_prf(preds, gold, level="atom")
    else:
        full = citation_prf_full(preds, gold, bucket_key=args.bucket_key)
        citation_block = {
            # Legacy flat fields (= corpus-micro); keep so old readers stay happy.
            "precision": full["corpus_micro"]["precision"],
            "recall": full["corpus_micro"]["recall"],
            "f1": full["corpus_micro"]["f1"],
            "n_samples": full["corpus_micro"]["n_samples"],
            # New structured fields.
            "corpus_micro": full["corpus_micro"],
            "sample_macro": full["sample_macro"],
            "by_bucket": full["by_bucket"],
        }

    metrics: dict = {
        "scorer": "prf",
        "level": args.level,
        "bucket_key": args.bucket_key,
        "citation": citation_block,
        "trust_classification": trust_classification_acc(preds, gold),
    }
    if args.level != "atom":
        metrics["per_sample"] = full["per_sample"]

    # Optional paired bootstrap vs a baseline predictions file.
    if args.baseline_preds and args.level != "atom":
        base_preds = load_jsonl(args.baseline_preds, Prediction)  # type: ignore[assignment]
        base_full = citation_prf_full(base_preds, gold, bucket_key=args.bucket_key)
        base_by_id = {x["sample_id"]: x for x in base_full["per_sample"]}
        triples = [
            (x["f1"], base_by_id[x["sample_id"]]["f1"], x["bucket"])
            for x in full["per_sample"]
            if x["sample_id"] in base_by_id
        ]
        if triples:
            a, b, bk = zip(*triples)
            metrics["paired_bootstrap_vs_baseline"] = paired_bootstrap_f1(
                list(a), list(b), iters=args.bootstrap_iters
            )
            bb: dict[str, dict] = {}
            for bucket in sorted(set(bk)):
                rows = [(ai, bi) for ai, bi, bki in zip(a, b, bk) if bki == bucket]
                if len(rows) >= 5:
                    ai, bi = zip(*rows)
                    bb[bucket] = paired_bootstrap_f1(
                        list(ai), list(bi), iters=args.bootstrap_iters
                    )
            metrics["paired_bootstrap_by_bucket"] = bb
            metrics["baseline_preds"] = str(args.baseline_preds)

    # TROVE-style 13-metric scorer (Track + Relation, Macro + Micro).
    if args.with_relation and args.level != "atom":
        metrics["trove"] = citation_prf_with_relation(preds, gold)

    # WiCE max-over-equivalent-gold-groups scorer.
    if args.with_wice and args.level != "atom":
        from src.eval.wice_scorer import score_wice
        metrics["wice"] = score_wice(preds, gold)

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
    # Console output skips the noisy per_sample dump.
    printable = {k: v for k, v in metrics.items() if k != "per_sample"}
    print(json.dumps(printable, ensure_ascii=False, indent=2))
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


def _run_minicheck(args, preds):
    """MiniCheck-FlanT5-Large local fact-verifier (no API)."""
    from src.eval.llm_judge import aggregate_by_dataset
    from src.eval.minicheck_judge import MiniCheckScorer, score_longbench_cite

    # Single scorer instance reused across all preds (model loaded once).
    scorer = MiniCheckScorer(
        model_name=args.judge_model or MiniCheckScorer.MODEL_NAME,
        batch_size=args.minicheck_batch_size,
    )

    per_sample: list[dict] = []
    for pred in preds:
        per_sample.append(
            score_longbench_cite(
                pred,
                scorer=scorer,
                support_thresholds=(args.minicheck_high, args.minicheck_low),
                uncited_strategy=args.uncited_strategy,
            )
        )

    agg = aggregate_by_dataset(per_sample)
    metrics = {
        "scorer": "minicheck",
        "judge_model": scorer.model_name,
        "uncited_strategy": args.uncited_strategy,
        "support_thresholds": [args.minicheck_high, args.minicheck_low],
        **agg,
        "per_sample": per_sample,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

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
    p.add_argument("--scorer", choices=["prf", "llm-judge", "minicheck"], default="llm-judge")
    p.add_argument("--level", choices=["sentence", "atom"], default="sentence")
    p.add_argument("--judge-model", default=None, help="judge LLM (default: env JUDGE_MODEL)")
    p.add_argument(
        "--uncited-strategy",
        choices=["strict", "lenient", "skip"],
        default="strict",
        help="(minicheck) how to score statements with no cite. strict=missing(0); "
        "lenient=ok(1); skip=drop from denominator",
    )
    p.add_argument(
        "--minicheck-high",
        type=float,
        default=0.85,
        help="(minicheck) P(supported) >= high → fully supported (recall=1.0)",
    )
    p.add_argument(
        "--minicheck-low",
        type=float,
        default=0.5,
        help="(minicheck) P(supported) >= low → partially supported (recall=0.5)",
    )
    p.add_argument(
        "--minicheck-batch-size",
        type=int,
        default=16,
        help="(minicheck) batch size for fact-verifier forward pass",
    )
    p.add_argument(
        "--bucket-key",
        default="difficulty",
        help="(prf, sentence level) Sample.meta key used for by-bucket F1",
    )
    p.add_argument(
        "--baseline-preds",
        default=None,
        help="(prf, sentence level) Prediction JSONL of a baseline; enables paired bootstrap",
    )
    p.add_argument(
        "--bootstrap-iters",
        type=int,
        default=5000,
        help="number of bootstrap resamples when --baseline-preds is given",
    )
    p.add_argument(
        "--with-relation",
        action="store_true",
        help="(prf, sentence level) also compute TROVE-style 13-metric Track+Relation scores",
    )
    p.add_argument(
        "--with-wice",
        action="store_true",
        help="(prf, sentence level) also compute WiCE-style max-over-equivalent-gold-groups F1",
    )
    p.add_argument("--out", required=True)
    args = p.parse_args()

    preds: list[Prediction] = load_jsonl(args.predictions, Prediction)  # type: ignore[assignment]

    if args.scorer == "prf":
        if not args.gold:
            raise SystemExit("--gold is required for --scorer prf")
        gold: list[Sample] = load_jsonl(args.gold, Sample)  # type: ignore[assignment]
        _run_prf(args, preds, gold)
    elif args.scorer == "minicheck":
        _run_minicheck(args, preds)
    else:
        _run_llm_judge(args, preds)


if __name__ == "__main__":
    main()
