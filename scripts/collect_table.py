"""Aggregate per-cell *.score.json files into a single markdown headline table.

Walks `results/_main_table/<dataset>/<method>.score.json`, extracts the
headline F1 from each scorer's known output shape, and emits a 2-D table
ready to paste into the report / PPT.

Output sources understood:
  * MiniCheck / GPT-4o LLM-judge   → `avg_citation_f1` (or `citation_f1`)
  * TROVE official scorer bridge   → `trove_official.avg_f1`
  * Legacy set-PRF (`run_eval.py --scorer prf`) → `citation.f1`

Usage:
    uv run python scripts/collect_table.py \\
        --results-dir results/_main_table \\
        --out results/_main_table/headline_table.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional


def _extract_headline_f1(d: dict) -> Optional[float]:
    """Pull a single headline F1 from any of the scorers' output shapes."""
    # MiniCheck / LLM-judge aggregated (run_eval.py output)
    if "avg_citation_f1" in d:
        return float(d["avg_citation_f1"])
    # Per-sample LLM-judge (rare; run_eval.py wraps with aggregate)
    if "citation_f1" in d and isinstance(d["citation_f1"], (int, float)):
        return float(d["citation_f1"])
    # TROVE official bridge
    if "trove_official" in d and isinstance(d["trove_official"], dict):
        v = d["trove_official"].get("avg_f1")
        if v is not None:
            return float(v)
    # legacy set-PRF (run_eval.py --scorer prf)
    if "citation" in d and isinstance(d["citation"], dict):
        v = d["citation"].get("f1")
        if v is not None:
            return float(v)
    return None


def _extract_extras(d: dict) -> dict[str, str]:
    """Pull a few side-channel fields useful for the headline table footer."""
    out: dict[str, str] = {}
    for k in ("scorer", "n_total", "judge_model"):
        if k in d:
            out[k] = str(d[k])
    # Per-dataset n if available
    scores = d.get("scores")
    if isinstance(scores, dict):
        ns = []
        for ds_k, ds_v in scores.items():
            if isinstance(ds_v, dict) and "n" in ds_v:
                ns.append(f"{ds_k}={int(ds_v['n'])}")
        if ns:
            out["per_dataset_n"] = ", ".join(ns)
    return out


def find_score_files(root: Path) -> dict[str, dict[str, dict]]:
    """Return `{dataset_dir: {method_name: {f1, extras...}}}`."""
    table: dict[str, dict[str, dict]] = {}
    if not root.exists():
        return table
    for ds_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        ds_name = ds_dir.name
        cell: dict[str, dict] = {}
        for score_path in sorted(ds_dir.glob("*.score.json")):
            try:
                d = json.loads(score_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            method = score_path.stem
            if method.endswith(".score"):
                method = method[: -len(".score")]
            f1 = _extract_headline_f1(d)
            extras = _extract_extras(d)
            cell[method] = {"f1": f1, **extras, "_path": str(score_path)}
        if cell:
            table[ds_name] = cell
    return table


def render_markdown(table: dict[str, dict[str, dict]]) -> str:
    if not table:
        return "_(no score files found)_\n"
    datasets = sorted(table.keys())

    # Union of all method names across datasets, preserving a stable sort.
    all_methods: set[str] = set()
    for ds in datasets:
        all_methods.update(table[ds].keys())
    methods = sorted(all_methods)

    lines: list[str] = []
    lines.append("# Main results table (auto-generated)\n")
    lines.append("> F1 = citation F1 from the dataset's primary scorer "
                 "(MiniCheck for LBC/ASQA, TROVE-official for TROVE, set-PRF for fixtures).\n")
    lines.append("| Method | " + " | ".join(datasets) + " |")
    lines.append("|---|" + "|".join(["---"] * len(datasets)) + "|")
    for m in methods:
        row = [m]
        for ds in datasets:
            cell = table[ds].get(m)
            if cell is None or cell.get("f1") is None:
                row.append("—")
            else:
                row.append(f"{cell['f1']:.4f}")
        lines.append("| " + " | ".join(row) + " |")

    # Footer with per-dataset / per-method metadata for traceability.
    lines.append("\n## Per-cell details\n")
    for ds in datasets:
        lines.append(f"### {ds}\n")
        lines.append("| Method | F1 | scorer | n / extras |")
        lines.append("|---|---|---|---|")
        for m in sorted(table[ds]):
            cell = table[ds][m]
            f1 = cell.get("f1")
            f1_s = f"{f1:.4f}" if f1 is not None else "—"
            extras_parts: list[str] = []
            for k, v in cell.items():
                if k in ("f1", "_path"):
                    continue
                extras_parts.append(f"{k}={v}")
            lines.append(
                f"| {m} | {f1_s} | {cell.get('scorer', '?')} | "
                f"{'; '.join(extras_parts) or '—'} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", required=True,
                   help="root with <dataset>/*.score.json subdirs")
    p.add_argument("--out", required=True, help="markdown output path")
    args = p.parse_args()

    root = Path(args.results_dir)
    table = find_score_files(root)
    md = render_markdown(table)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")

    n_cells = sum(len(v) for v in table.values())
    print(f"[ok] {len(table)} dataset(s), {n_cells} cells → {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
