"""Run the attribution Pipeline end-to-end on a sample JSONL.

Reads `Sample` records from JSONL (already in internal schema; e.g. produced
by dumping `src.data.longbench_cite.load_longbench_cite(...)` to JSONL),
runs `Pipeline(backend).run(sample)` for each, writes `Prediction` JSONL.

Pair with `scripts/run_eval.py` for metrics.

Usage::

    uv run python scripts/run_pipeline.py \
        --samples data/paraphrase_testset/mock.jsonl \
        --backend mock --limit 10 \
        --out results/mock_dryrun_predictions.jsonl
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

from src.attribution.pipeline import Pipeline
from src.data.schema import Prediction, Sample, dump_jsonl, load_jsonl


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", required=True, help="Sample JSONL (internal schema)")
    p.add_argument("--backend", choices=("mock", "api", "local_gpu"), default="mock")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--decision-threshold", type=float, default=0.3)
    p.add_argument("--limit", type=int, default=None, help="run only first N samples")
    p.add_argument("--out", required=True, help="Prediction JSONL output path")
    p.add_argument(
        "--continue-on-error",
        action="store_true",
        help="log per-sample failures to <out>.errors.jsonl and keep going",
    )
    args = p.parse_args()

    samples: list[Sample] = load_jsonl(args.samples, Sample)  # type: ignore[assignment]
    if args.limit is not None:
        samples = samples[: args.limit]
    if not samples:
        print(f"no samples loaded from {args.samples}", file=sys.stderr)
        return 1

    pipe = Pipeline(
        compute_backend=args.backend,
        top_k=args.top_k,
        decision_threshold=args.decision_threshold,
    )

    preds: list[Prediction] = []
    errors: list[dict] = []
    for s in samples:
        try:
            preds.append(pipe.run(s))
        except Exception as e:  # noqa: BLE001
            if not args.continue_on_error:
                raise
            errors.append(
                {"sample_id": s.sample_id, "error": str(e), "traceback": traceback.format_exc()}
            )

    n = dump_jsonl(preds, args.out)
    print(f"wrote {n} predictions to {args.out}  (backend={args.backend})")
    if errors:
        err_path = Path(args.out).with_suffix(".errors.jsonl")
        with err_path.open("w", encoding="utf-8") as f:
            for e in errors:
                import json as _json

                f.write(_json.dumps(e, ensure_ascii=False) + "\n")
        print(f"  ⚠ {len(errors)} sample(s) failed → {err_path}")

    # Token usage breakdown — empty under the mock backend.
    from src.telemetry.token_tracker import get_tracker

    summary = get_tracker().format_summary()
    summary_path = Path(args.out).with_suffix(".usage.txt")
    summary_path.write_text(summary, encoding="utf-8")
    print()
    # Print to stdout, but tolerate ASCII-only consoles (Windows GBK).
    try:
        print(summary)
    except UnicodeEncodeError:
        print(summary.encode("ascii", "replace").decode("ascii"))
    print(f"\n(token usage also written to {summary_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
