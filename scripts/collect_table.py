"""Aggregate per-cell score files into a single markdown headline table.

Walks dataset directories under `--results-dir` (one or more), extracts the
headline F1 from each scorer's known output shape, and emits a 2-D table
ready to paste into the report / PPT.

Output sources understood:
  * MiniCheck / GPT-4o LLM-judge   → `avg_citation_f1` (or `citation_f1`)
  * TROVE official scorer bridge   → `trove_official.avg_f1`
  * ALCE TRUE scorer (ASQA)        → `citation_rec` + `citation_prec` (% scale)
  * WiCE max-F1 sweep              → `best.macro_f1`
  * Legacy set-PRF                 → `citation.f1`

Usage:
    uv run python scripts/collect_table.py \\
        --results-dir results/_main_table results/_wice \\
        --out results/_main_table/headline_table.md \\
        --exclude '(?i)(smoke|vanilla|_c0\\.|_k\\d|dev50|nojsd|reuse|fixed|_logprob|_floor|topk\\d)'
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Optional


def _extract_headline_f1(d: dict) -> Optional[float]:
    """Pull a single headline F1 from any of the scorers' output shapes.

    All shapes are normalized to [0, 1] F1.
    """
    # MiniCheck / LLM-judge aggregated (run_eval.py output)
    if "avg_citation_f1" in d:
        return float(d["avg_citation_f1"])
    if "citation_f1" in d and isinstance(d["citation_f1"], (int, float)):
        return float(d["citation_f1"])
    # TROVE official bridge
    if "trove_official" in d and isinstance(d["trove_official"], dict):
        v = d["trove_official"].get("avg_f1")
        if v is not None:
            return float(v)
    # ALCE TRUE scorer (ASQA): rec/prec in percent scale, compute F1
    if "citation_rec" in d and "citation_prec" in d:
        rec = float(d["citation_rec"]) / 100.0
        prec = float(d["citation_prec"]) / 100.0
        if rec + prec > 0:
            return 2 * rec * prec / (rec + prec)
        return 0.0
    # WiCE max-F1 sweep (best of τ grid)
    if "best" in d and isinstance(d["best"], dict):
        v = d["best"].get("macro_f1")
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
    for k in ("scorer", "n_total", "judge_model", "method", "split"):
        if k in d and not isinstance(d[k], (dict, list)):
            out[k] = str(d[k])
    scores = d.get("scores")
    if isinstance(scores, dict):
        ns = []
        for ds_k, ds_v in scores.items():
            if isinstance(ds_v, dict) and "n" in ds_v:
                ns.append(f"{ds_k}={int(ds_v['n'])}")
        if ns:
            out["per_dataset_n"] = ", ".join(ns)
    return out


_SCORE_PATTERNS = ("*.score.json", "*.alce.json.score")


def find_score_files(roots: list[Path], exclude_re: Optional[re.Pattern]
                     ) -> dict[str, dict[str, dict]]:
    """Return `{dataset_dir: {method_name: {f1, extras...}}}`.

    Scans each root for direct subdirectories; each subdir is one dataset.
    If a root itself contains score files at its top level, the root's own
    basename becomes the dataset (used for `results/_wice/`).
    """
    table: dict[str, dict[str, dict]] = {}

    def _scan_dir(ds_name: str, ds_dir: Path) -> None:
        cell: dict[str, dict] = {}
        for pat in _SCORE_PATTERNS:
            for score_path in sorted(ds_dir.glob(pat)):
                try:
                    d = json.loads(score_path.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, OSError):
                    continue
                method = score_path.name
                for suffix in (".alce.json.score", ".score.json"):
                    if method.endswith(suffix):
                        method = method[: -len(suffix)]
                        break
                if exclude_re and exclude_re.search(method):
                    continue
                f1 = _extract_headline_f1(d)
                extras = _extract_extras(d)
                cell[method] = {"f1": f1, **extras, "_path": str(score_path)}
        if cell:
            # Merge if dataset already exists (e.g. wice top-level + subdir)
            table.setdefault(ds_name, {}).update(cell)

    for root in roots:
        if not root.exists():
            continue
        subdirs = [p for p in sorted(root.iterdir()) if p.is_dir()]
        # If root has score files directly, treat the root as a dataset.
        has_direct = any(
            list(root.glob(pat)) for pat in _SCORE_PATTERNS
        )
        if has_direct:
            ds_name = root.name.lstrip("_")
            _scan_dir(ds_name, root)
        for ds_dir in subdirs:
            _scan_dir(ds_dir.name, ds_dir)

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


_DEFAULT_EXCLUDE = (
    r"(?i)(smoke|vanilla|_c0\.|_k\d|_dev50|_AC2|nojsd|reuse|fixed|_logprob"
    r"|_floor|_topk\d|_51_tuned|dna_full|dna50_api|dna51_api|on_lc8b|^M2_)"
)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", required=True, nargs="+",
                   help="one or more roots; each may contain dataset subdirs "
                        "or be a single-dataset dir itself (e.g. results/_wice)")
    p.add_argument("--out", required=True, help="markdown output path")
    p.add_argument("--exclude", default=_DEFAULT_EXCLUDE,
                   help="regex; method names matching it are dropped. "
                        "Default drops sweep / smoke / ablation cells; pass --exclude='' to keep everything.")
    args = p.parse_args()

    exclude_re = re.compile(args.exclude) if args.exclude else None
    roots = [Path(r) for r in args.results_dir]
    table = find_score_files(roots, exclude_re)
    md = render_markdown(table)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")

    n_cells = sum(len(v) for v in table.values())
    print(f"[ok] {len(table)} dataset(s), {n_cells} cells -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
