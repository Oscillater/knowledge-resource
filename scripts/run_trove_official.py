"""Bridge: run our Prediction JSONL through TROVE's official 13-metric scorer.

The vendored upstream `vendor/trove/metrics.py` defines the canonical
Macro/Micro × Track/Relation P/R/F1 computation (ACL 2025). To enable an
apples-to-apples comparison with TROVE-paper numbers, we:

  1. Convert our `Prediction` + `Sample` rows into upstream-expected dicts
     (`global_res_json` + `ground_truth_global`, see export_to_trove_format.py).
  2. Call the upstream `compute_count` + `compute_metrics` directly — bypassing
     `vendor/trove/metrics.py::get_evaluation` (which depends on `jsonlines`
     and hardcodes a 4-file naming convention).
  3. Optionally also run our own `legacy_prf.citation_prf_with_relation`
     and print a side-by-side comparison so any口径 drift becomes visible.

Output: a JSON file with `{trove_official: {...13 metrics...}, legacy_prf:
{...similar metrics...}}` plus per-sample breakdowns. The `avg_f1` field
is the official TROVE headline.

Usage::

    uv run python scripts/run_trove_official.py \\
        --preds  results/_trove/dna50_api.preds.jsonl \\
        --gold   data/trove/trove_en50.jsonl \\
        --out    results/_trove/dna50_api.trove_official.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.data.schema import Prediction, Sample, load_jsonl

# Inverse of src/data/trove._RELATION_MAP. TROVE uses 4-way labels in code
# (Quotation/Compression/Inference/Negation) but our pipeline only emits 3.
_RELATION_OUT: dict[str, str] = {
    "quotation": "Quotation",
    "compression": "Compression",
    "inference": "Inference",
}


def _strip_trove_prefix(chunk_id: str) -> str | None:
    """`trove::0-3` → `0-3`. Returns None for non-TROVE chunk ids."""
    if chunk_id.startswith("trove::"):
        return chunk_id.split("::", 1)[1]
    return None


def build_trove_rows(
    preds: list[Prediction], gold: list[Sample]
) -> tuple[list[dict], int, int]:
    """Convert our internal records to the TROVE upstream dict-row format.

    Returns: (rows, n_skipped_unaligned, n_skipped_bad_id).
    """
    gold_by_id = {s.sample_id: s for s in gold}
    rows: list[dict] = []
    n_unaligned = 0
    n_bad_id = 0
    for pred in preds:
        g = gold_by_id.get(pred.sample_id)
        if g is None:
            n_unaligned += 1
            continue
        gt_global: dict[str, str] = {}
        for c in g.gold_citations:
            for cid in c.chunk_ids:
                key = _strip_trove_prefix(cid)
                if key is None:
                    n_bad_id += 1
                    continue
                gt_global[key] = _RELATION_OUT.get(c.relation, "Quotation")
        global_res: dict[str, str] = {}
        for c in pred.predicted_citations:
            for cid in c.chunk_ids:
                key = _strip_trove_prefix(cid)
                if key is None:
                    n_bad_id += 1
                    continue
                global_res.setdefault(key, _RELATION_OUT.get(c.relation, "Quotation"))
        rows.append(
            {
                "id": pred.sample_id,
                "global_res_json": global_res,
                "ground_truth_global": gt_global,
            }
        )
    return rows, n_unaligned, n_bad_id


def run_official_evaluation(rows: list[dict]) -> tuple[dict, dict]:
    """Drive vendor/trove/metrics.py's compute_count + compute_metrics directly.

    Avoids the upstream `get_evaluation`'s `jsonlines` + `json_repair`
    dependencies; we already have parsed dicts in memory.
    """
    # Inject vendor/trove on sys.path for the import.
    vendor_dir = (Path(__file__).resolve().parent.parent / "vendor" / "trove").resolve()
    if not vendor_dir.exists():
        raise RuntimeError(
            f"vendor/trove not found at {vendor_dir}. "
            "Run: git clone https://github.com/ZNLP/TROVE vendor/trove"
        )
    # vendor/trove/metrics.py top-level imports `jsonlines` and `json_repair`
    # which aren't in our pyproject. We only call pure-Python helpers
    # (compute_count / compute_metrics / filter_not_digital) that don't use
    # those modules, so we stub them out before importing.
    import types as _types

    _stubbed: list[str] = []
    for mod in ("jsonlines", "json_repair"):
        if mod not in sys.modules:
            sys.modules[mod] = _types.ModuleType(mod)
            _stubbed.append(mod)
    # json_repair exports `repair_json`; provide a no-op so the symbol exists.
    if "json_repair" in _stubbed:
        sys.modules["json_repair"].repair_json = lambda s: s  # type: ignore[attr-defined]

    sys.path.insert(0, str(vendor_dir))
    try:
        from metrics import (
            compute_count,
            compute_metrics,
            filter_not_digital,
        )
    finally:
        sys.path.remove(str(vendor_dir))
        for mod in _stubbed:
            sys.modules.pop(mod, None)

    metrics_dict: dict[str, list[dict]] = {}
    n_skipped_ground_zero = 0
    for line in rows:
        ground_truth = line["ground_truth_global"]
        local_res = line["global_res_json"]
        local_res = filter_not_digital(local_res)
        if len(ground_truth) == 0:
            n_skipped_ground_zero += 1
            continue
        # Upstream compute_count enters pdb when ground_ids is empty;
        # the len(ground_truth)==0 check above prevents that.
        correct_track, correct_relation, len_ground, len_predict = compute_count(
            local_res, ground_truth
        )
        entry = {
            "correct_track": correct_track,
            "correct_relation": correct_relation,
            "len_ground": len_ground,
            "len_predict": len_predict,
        }
        metrics_dict.setdefault(line["id"], []).append(entry)

    if not metrics_dict:
        return {}, {"n_skipped_ground_zero": n_skipped_ground_zero}

    # compute_metrics prints to stdout; redirect to swallow noise.
    import io
    import contextlib

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        metric_all, each_metric_dict = compute_metrics(metrics_dict)
    return metric_all, {
        "n_samples": len(metrics_dict),
        "n_skipped_ground_zero": n_skipped_ground_zero,
        "per_sample": each_metric_dict,
        "stdout": buf.getvalue().strip(),
    }


def run_legacy_for_comparison(preds: list[Prediction], gold: list[Sample]) -> dict:
    """Run our local TROVE-style 13-metric scorer for side-by-side validation."""
    from src.eval.legacy_prf import citation_prf_with_relation

    return citation_prf_with_relation(preds, gold)


def _diff_metric(label: str, official: float, legacy: float) -> str:
    delta = legacy - official
    flag = "  " if abs(delta) < 0.01 else ("⚠ " if abs(delta) < 0.03 else "❌")
    return f"{flag}{label:24s} official={official:.4f}  legacy={legacy:.4f}  Δ={delta:+.4f}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preds", required=True, help="our Prediction JSONL")
    p.add_argument("--gold", required=True, help="TROVE Sample JSONL")
    p.add_argument("--out", required=True, help="output JSON with both scorer results")
    p.add_argument(
        "--no-legacy", action="store_true", help="skip the legacy_prf comparison column"
    )
    args = p.parse_args()

    preds: list[Prediction] = load_jsonl(args.preds, Prediction)  # type: ignore[assignment]
    gold: list[Sample] = load_jsonl(args.gold, Sample)  # type: ignore[assignment]

    rows, n_unaligned, n_bad_id = build_trove_rows(preds, gold)
    print(
        f"[ok] built {len(rows)} TROVE-format rows "
        f"(skipped {n_unaligned} unaligned preds, {n_bad_id} non-trove chunk_ids)",
        file=sys.stderr,
    )

    official_metrics, official_info = run_official_evaluation(rows)
    out_record: dict = {
        "scorer": "trove_official",
        "n_preds": len(preds),
        "n_gold": len(gold),
        "n_rows_scored": len(rows),
        "trove_official": official_metrics,
        "trove_official_info": {
            k: v for k, v in official_info.items() if k != "per_sample"
        },
    }

    if not args.no_legacy:
        legacy = run_legacy_for_comparison(preds, gold)
        out_record["legacy_prf"] = legacy

        if official_metrics:
            print("\n=== TROVE official vs legacy_prf ===", file=sys.stderr)
            for k in [
                "macro_track_p",
                "macro_track_r",
                "macro_track_f1",
                "macro_relation_p",
                "macro_relation_r",
                "macro_relation_f1",
                "micro_track_p",
                "micro_track_r",
                "micro_track_f1",
                "micro_relation_p",
                "micro_relation_r",
                "micro_relation_f1",
                "avg_f1",
            ]:
                off = float(official_metrics.get(k, 0.0))
                leg = float(legacy.get(k, 0.0))
                print(_diff_metric(k, off, leg), file=sys.stderr)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(out_record, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\n[ok] wrote → {out_path}", file=sys.stderr)
    if official_metrics:
        print(
            f"[headline] TROVE avg_f1 = {official_metrics.get('avg_f1', 0.0):.4f}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
