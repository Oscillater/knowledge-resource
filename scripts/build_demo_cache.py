"""Build demo cache from existing experiment results (no API calls).

For each demo sample (from src/demo/cache/samples/*.json) × supported mode,
look up the corresponding prediction in `results/_main_table_runs/exp*.preds.jsonl`
and (for block_dna) the signal matrix in `exp09_block_dna_qwen.debug.jsonl`.
Build the HTML body the same way `_render_live` would, then dump to
`src/demo/cache/<demo_label>_<mode>.json`.

Modes vs available data:
  * block_dna  -> rich HTML with sim/nli/jsd hover (debug.jsonl available)
  * dna / bm25 / bge -> citation-only HTML (no signal matrix; tooltip shows
    only "this chunk was selected" without per-signal breakdown)

Usage:
    uv run python scripts/build_demo_cache.py
    uv run python scripts/build_demo_cache.py --force
"""
from __future__ import annotations

import argparse
import json
import sys
from html import escape as html_escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.schema import Chunk, Prediction, Sample
from src.demo.gradio_app import (
    _CACHE_DIR,
    _DEMO_SAMPLES,
    _atom_dbg_row,
    _atom_span,
    _css,
    _debug_table,
    _legend_html,
    _parse_docs,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "_main_table_runs"

# (mode, preds_file, debug_file_or_None)
MODE_SOURCES = {
    "block_dna": ("exp09_block_dna_qwen.preds.jsonl", "exp09_block_dna_qwen.debug.jsonl"),
    "dna":       ("exp07_dna_sent_qwen.preds.jsonl",  None),
    "bm25":      ("exp04_bm25_qwen.preds.jsonl",      None),
    "bge":       ("exp05_bge_qwen.preds.jsonl",       None),
}


def _load_jsonl(path: Path) -> list[dict]:
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _build_html_from_preds(sample: Sample, pred: Prediction,
                           debug_row: dict | None, mode: str = "") -> str:
    """Build the demo HTML using a pre-computed Prediction (and optional debug)."""
    chunks = [c for d in sample.docs for c in d.chunks]
    cid_to_idx = {c.chunk_id: i for i, c in enumerate(chunks)}

    out: list[str] = [
        _css(),
        f"<p class='meta'>Cached result · {len(chunks)} chunks · "
        f"{len(pred.statements)} statements · {len(pred.predicted_citations)} citation groups</p>",
        _legend_html(),
        "<h4>Generated answer</h4>",
        "<div style='line-height:2.2'>",
    ]
    dbg_rows: list[str] = []

    # If we have a debug row, use atom-level signal matrices.
    if debug_row and debug_row.get("topk_per_atom"):
        for entry in debug_row["topk_per_atom"]:
            atom = entry["atom"]
            cands = entry.get("candidates", [])
            # Convert debug candidates -> per_chunk tuples expected by _atom_span/_atom_dbg_row
            # debug `c_idx` indexes into the original flattened candidate list which matches
            # our chunk list 1:1 because WiCE/TROVE/LBC pre-split chunks the same way.
            per_chunk: list[tuple[float, str, dict]] = [(0.0, "balanced", {"sim": 0, "nli": 0, "jsd": 0}) for _ in chunks]
            for cand in cands:
                ci = cand.get("c_idx")
                if ci is None or ci >= len(chunks):
                    continue
                per_chunk[ci] = (
                    float(cand.get("fusion", 0.0)),
                    cand.get("route", "balanced"),
                    {
                        "sim": float(cand.get("sim", 0.0)),
                        "nli": float(cand.get("nli", 0.0)),
                        "jsd": float(cand.get("jsd", 0.0)),
                    },
                )
            out.append(_atom_span(atom, chunks, per_chunk))
            dbg_rows.append(_atom_dbg_row(atom, per_chunk))
        out.append("</div>")
        if dbg_rows and chunks:
            out.append(_debug_table(chunks, dbg_rows))
        return "\n".join(out)

    # Otherwise (no debug data): plain statement-by-statement rendering with
    # the model's chosen evidence snippets inlined. We DON'T pretend to have a
    # signal matrix — the original cite uses sentence-level indices that don't
    # map to the demo's block-level chunk_ids, so any attempt to color atoms
    # by per-chunk fusion would mismatch the namespace and end up all-red.
    out.append("</div>")  # close the open answer div from earlier
    out.append("<h4>Statements &amp; cited evidence</h4>")
    out.append("<div style='line-height:1.6'>")
    for i, st in enumerate(pred.statements, 1):
        out.append(
            f"<div style='margin:0.6em 0;padding:0.5em 0.7em;"
            f"border-left:3px solid #4a90e2;background:#f7faff;'>"
            f"<div><b>S{i}.</b> {html_escape(st.statement)}</div>"
        )
        cites = [c for c in (st.citation or []) if c and c.cite]
        if cites:
            out.append("<ul style='margin:0.4em 0 0 1.2em;padding:0;'>")
            for c in cites:
                snippet = html_escape(c.cite.strip())
                if len(snippet) > 280:
                    snippet = snippet[:280] + "…"
                out.append(
                    f"<li style='color:#444;font-size:0.9em;'>"
                    f"<span style='color:#888;'>cite&nbsp;</span>{snippet}"
                    f"</li>"
                )
            out.append("</ul>")
        else:
            out.append(
                "<div style='color:#a00;font-size:0.9em;margin-top:0.3em;'>"
                "(no citation produced for this statement)"
                "</div>"
            )
        out.append("</div>")
    out.append("</div>")
    if mode == "dna":
        note = (
            "<code>dna</code>(D&amp;A-Sent)在句级粒度上跑 sim + NLI + JSD 三信号融合。"
            "此视图展示 pipeline 选出的 statement 与其匹配的 evidence 句；"
            "要看每个候选块的三信号分数细节，切到 <code>block_dna</code> mode。"
        )
    else:  # bm25 / bge
        note = (
            f"<code>{mode}</code> 是单信号方法（"
            f"{'词法 BM25 打分' if mode == 'bm25' else 'BGE 嵌入余弦相似度'}），"
            "只产出 statement 与对应 evidence 的配对。要看三信号融合 hover 切到 "
            "<code>block_dna</code> mode。"
        )
    out.append(f"<p class='meta'>{note}</p>")
    return "\n".join(out)


def _find_prediction(preds: list[dict], sample_id: str) -> Prediction | None:
    for p in preds:
        if p.get("sample_id") == sample_id:
            return Prediction.model_validate(p)
    return None


def _find_debug(debug_rows: list[dict] | None, sample_id: str) -> dict | None:
    if not debug_rows:
        return None
    for r in debug_rows:
        if r.get("sample_id") == sample_id:
            # debug.jsonl is per-statement; we collapse all atoms from the sample.
            # First match-and-return; then keep collecting more for the same sid.
            collected = {"sample_id": sample_id, "topk_per_atom": []}
            for r2 in debug_rows:
                if r2.get("sample_id") == sample_id:
                    collected["topk_per_atom"].extend(r2.get("topk_per_atom", []))
            return collected
    return None


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--force", action="store_true", help="Overwrite existing cache files")
    p.add_argument("--modes", nargs="+", default=list(MODE_SOURCES.keys()))
    args = p.parse_args()

    if not _DEMO_SAMPLES:
        print("ERROR: No demo samples found in src/demo/cache/samples/", file=sys.stderr)
        return 1

    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    skipped = 0
    failed = 0

    # Pre-load all mode source files
    mode_data: dict[str, tuple[list[dict], list[dict] | None]] = {}
    for mode in args.modes:
        if mode not in MODE_SOURCES:
            print(f"[skip] unknown mode: {mode}", file=sys.stderr)
            continue
        preds_fn, debug_fn = MODE_SOURCES[mode]
        preds_path = RESULTS_DIR / preds_fn
        if not preds_path.exists():
            print(f"[skip] preds file missing: {preds_path}", file=sys.stderr)
            continue
        preds = _load_jsonl(preds_path)
        debug = None
        if debug_fn:
            debug_path = RESULTS_DIR / debug_fn
            if debug_path.exists():
                debug = _load_jsonl(debug_path)
            else:
                print(f"  [warn] {mode} debug file missing: {debug_path}", file=sys.stderr)
        mode_data[mode] = (preds, debug)

    for s in _DEMO_SAMPLES:
        sid = s["sample_id"]
        label = s["demo_label"]
        # Build Sample object once
        sample = Sample(
            sample_id=sid,
            question=s["question"],
            docs=_parse_docs(s["docs_text"]),
            answer=s.get("answer", ""),
        )

        for mode, (preds, debug) in mode_data.items():
            out_path = _CACHE_DIR / f"{label}_{mode}.json"
            if out_path.exists() and not args.force:
                print(f"[cache] {label} × {mode}")
                skipped += 1
                continue
            pred = _find_prediction(preds, sid)
            if pred is None:
                print(f"  [miss] {label} × {mode}: sample_id={sid} not in preds", file=sys.stderr)
                failed += 1
                continue
            dbg = _find_debug(debug, sid)
            try:
                html_body = _build_html_from_preds(sample, pred, dbg, mode=mode)
            except Exception as e:
                print(f"  [error] {label} × {mode}: {e}", file=sys.stderr)
                failed += 1
                continue
            payload = {
                "sample_id": sid,
                "demo_label": label,
                "mode": mode,
                "question": s["question"],
                "has_signal_matrix": dbg is not None,
                "html": html_body,
                "prediction": json.loads(pred.model_dump_json()),
            }
            out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                encoding="utf-8")
            sig = "rich" if dbg else "citation-only"
            print(f"[ok]    {label} × {mode}  ({sig}, {out_path.stat().st_size // 1024} KB)")
            total += 1

    print()
    print(f"DONE  generated={total}  cached(skipped)={skipped}  failed={failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
