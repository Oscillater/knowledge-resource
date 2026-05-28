"""Run the attribution Pipeline end-to-end on a sample JSONL.

Reads `Sample` records from JSONL (already in internal schema; e.g. produced
by dumping `src.data.longbench_cite.load_longbench_cite(...)` to JSONL),
runs `Pipeline(backend).run(sample)` for each, writes `Prediction` JSONL.

Pair with `scripts/run_eval.py` for metrics.

Usage::

    uv run python scripts/run_pipeline.py \
        --samples data/longbench_cite/lbc_chat_full50.jsonl \
        --backend mock --limit 10 \
        --out results/mock_dryrun_predictions.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

from src.attribution.pipeline import Pipeline
from src.data.schema import Prediction, Sample, load_jsonl


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", required=True, help="Sample JSONL (internal schema)")
    p.add_argument("--backend", choices=("mock", "api", "local_gpu"), default="mock")
    p.add_argument(
        "--mode",
        choices=("lac_s", "dna", "post_lcs", "bm25", "bge", "block_dna", "block_listwise"),
        default="lac_s",
        help="lac_s = official one-pass baseline; dna = atom + signal-fusion refinement; "
        "post_lcs = D&A without decomposition (statement-level NLI selection, paper baseline); "
        "bm25 = sim-only top-K via BM25 (no NLI, no decompose); "
        "bge = sim-only top-K via BGE embeddings; "
        "block_dna = D&A with sliding-window block candidates (LBC failure-mode fix)",
    )
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--decision-threshold", type=float, default=0.5,
                   help="Min fusion score for a cite to pass (default 0.5; was 0.3 before forced-top-3 fix)")
    p.add_argument("--max-cites-per-statement", type=int, default=2,
                   help="Max cites D&A emits per statement (default 2; was 3 before)")
    p.add_argument("--topk-per-atom", type=int, default=10,
                   help="BGE pre-filter top-K per atom (default 10; raise to 50 for high-recall scenarios like WiCE)")
    p.add_argument("--block-window", type=int, default=5,
                   help="(block_dna mode) sliding-window size in sentences per block")
    p.add_argument("--block-overlap", type=int, default=2,
                   help="(block_dna mode) overlap between adjacent blocks")
    p.add_argument(
        "--generator-name",
        choices=("qwen_vllm", "longcite"),
        default="longcite",
        help="(local_gpu only) which vLLM generator to load",
    )
    p.add_argument("--limit", type=int, default=None, help="run only first N samples")
    p.add_argument("--out", required=True, help="Prediction JSONL output path")
    p.add_argument(
        "--continue-on-error",
        action="store_true",
        help="log per-sample failures to <out>.errors.jsonl and keep going",
    )
    p.add_argument(
        "--debug-jsonl",
        default=None,
        help="(D&A only) write per-statement decompose+signal trace to this path",
    )
    p.add_argument(
        "--no-resume",
        action="store_true",
        help="overwrite --out / --debug-jsonl instead of resuming from existing rows",
    )
    p.add_argument(
        "--reuse-preds",
        default=None,
        help="(D&A) Prediction JSONL whose `prediction` (raw) and `statements` "
        "are reused instead of calling generator/postprocess. Avoids stochastic "
        "drift between the LAC-S baseline run and the D&A refinement run.",
    )
    args = p.parse_args()

    samples: list[Sample] = load_jsonl(args.samples, Sample)  # type: ignore[assignment]
    if args.limit is not None:
        samples = samples[: args.limit]
    if not samples:
        print(f"no samples loaded from {args.samples}", file=sys.stderr)
        return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    debug_path = Path(args.debug_jsonl) if args.debug_jsonl else None
    if debug_path is not None:
        debug_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids: set[str] = set()
    if args.no_resume:
        if out_path.exists():
            out_path.unlink()
        if debug_path is not None and debug_path.exists():
            debug_path.unlink()
    elif out_path.exists():
        try:
            existing = load_jsonl(out_path, Prediction)  # type: ignore[assignment]
            done_ids = {pred.sample_id for pred in existing}
            print(f"resume: {len(done_ids)} predictions already in {out_path}, will skip")
        except Exception as e:  # noqa: BLE001
            print(
                f"warn: failed to parse existing {out_path} ({e}); pass --no-resume to overwrite",
                file=sys.stderr,
            )

    debug_log: list[dict] | None = [] if args.debug_jsonl else None
    pipe = Pipeline(
        compute_backend=args.backend,
        mode=args.mode,
        generator_name=args.generator_name,
        top_k=args.top_k,
        decision_threshold=args.decision_threshold,
        max_cites_per_statement=args.max_cites_per_statement,
        topk_per_atom=args.topk_per_atom,
        block_window=args.block_window,
        block_overlap=args.block_overlap,
        debug_log=debug_log,
    )

    prebuilt_by_id: dict[str, Prediction] = {}
    if args.reuse_preds:
        prebuilt_path = Path(args.reuse_preds)
        if not prebuilt_path.exists():
            print(f"--reuse-preds: file not found: {prebuilt_path}", file=sys.stderr)
            return 1
        prebuilt_list = load_jsonl(prebuilt_path, Prediction)  # type: ignore[assignment]
        prebuilt_by_id = {p.sample_id: p for p in prebuilt_list}
        print(f"reuse-preds: loaded {len(prebuilt_by_id)} prebuilt predictions from {prebuilt_path}")

    errors: list[dict] = []
    n_written = 0
    n_skipped = 0
    preds_f = out_path.open("a", encoding="utf-8")
    debug_f = debug_path.open("a", encoding="utf-8") if debug_path is not None else None
    try:
        for s in samples:
            if s.sample_id in done_ids:
                n_skipped += 1
                continue
            before = len(debug_log) if debug_log is not None else 0
            try:
                prebuilt = prebuilt_by_id.get(s.sample_id) if prebuilt_by_id else None
                pred = pipe.run(s, prebuilt=prebuilt) if prebuilt is not None else pipe.run(s)
            except Exception as e:  # noqa: BLE001
                if not args.continue_on_error:
                    raise
                errors.append(
                    {"sample_id": s.sample_id, "error": str(e), "traceback": traceback.format_exc()}
                )
                continue
            preds_f.write(pred.model_dump_json() + "\n")
            preds_f.flush()
            if debug_f is not None and debug_log is not None:
                for entry in debug_log[before:]:
                    entry.setdefault("sample_id", s.sample_id)
                    debug_f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                debug_f.flush()
            n_written += 1
    finally:
        preds_f.close()
        if debug_f is not None:
            debug_f.close()

    print(
        f"wrote {n_written} new predictions to {out_path}  "
        f"(backend={args.backend} mode={args.mode}"
        + (f" generator={args.generator_name}" if args.backend == "local_gpu" else "")
        + f"; skipped {n_skipped} resumed)"
    )
    if debug_log is not None and args.debug_jsonl:
        print(f"  debug trace ({len(debug_log)} stmt entries) -> {args.debug_jsonl}")
    if errors:
        err_path = out_path.with_suffix(".errors.jsonl")
        with err_path.open("w", encoding="utf-8") as f:
            for e in errors:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        print(f"  ⚠ {len(errors)} sample(s) failed → {err_path}")

    # Token usage breakdown — empty under the mock backend.
    from src.telemetry.token_tracker import get_tracker

    summary = get_tracker().format_summary()
    summary_path = out_path.with_suffix(".usage.txt")
    summary_path.write_text(summary, encoding="utf-8")
    print()
    try:
        print(summary)
    except UnicodeEncodeError:
        print(summary.encode("ascii", "replace").decode("ascii"))
    print(f"\n(token usage also written to {summary_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
