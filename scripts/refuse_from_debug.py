"""Offline re-fusion of D&A predictions from a debug trace.

Reads `<smoke>.debug.jsonl` (per-statement candidate scores), the original
`Sample` JSONL (for sentence char-offsets via the same `text_split_by_punctuation`
that pipeline uses), and an existing `Prediction` JSONL (statement texts + meta),
and writes new prediction JSONLs at one or more `--threshold` values — without
calling the LLM again.

Useful for sweeping `decision_threshold` after a smoke run to find the best
operating point without re-spending the NLI budget.

Usage::

    uv run --no-sync python scripts/refuse_from_debug.py \
        --debug results/dna_smoke3_v2.debug.jsonl \
        --preds results/dna_smoke3_v2.preds.jsonl \
        --samples data/longbench_cite/lbc_chat_first5.jsonl \
        --thresholds 0.5 0.6 0.7 0.8 \
        --out-dir results/refuse_sweep
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.data.schema import CitationSpan, Prediction, Sample, dump_jsonl, load_jsonl
from src.utils.text_split import text_split_by_punctuation

_CAP = 3  # mirrors pipeline._DNA_MAX_CITES_PER_STATEMENT


def _build_sents_for(sample: Sample) -> list[dict]:
    """Recompute the sentence list the pipeline used for this sample.

    `_refine_with_dna` runs on the same `context` produced by `Pipeline.run`:
    in api+lac_s/dna mode the full first doc text is used as the sole chunk.
    """
    if not sample.docs:
        return []
    context = sample.docs[0].text
    return text_split_by_punctuation(context, return_dict=True)


def _refuse_one(
    stmt_text: str,
    debug_entry: dict,
    sents: list[dict],
    threshold: float,
) -> list[CitationSpan]:
    # selected: c_idx -> max fusion score across atoms
    selected: dict[int, float] = {}
    for atom_block in debug_entry.get("topk_per_atom", []):
        for c in atom_block["candidates"]:
            if c["fusion"] >= threshold:
                j = int(c["c_idx"])
                if c["fusion"] > selected.get(j, -1.0):
                    selected[j] = float(c["fusion"])
    if not selected:
        return []
    ordered = sorted(selected.keys(), key=lambda j: (-selected[j], j))[:_CAP]
    return [
        CitationSpan(
            st_sent=int(sents[j]["c_idx"]),
            ed_sent=int(sents[j]["c_idx"]),
            start_char=int(sents[j]["start_idx"]),
            end_char=int(sents[j]["end_idx"]),
            cite=str(sents[j]["content"]),
        )
        for j in ordered
    ]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--debug", required=True, help="debug jsonl from --debug-jsonl run")
    p.add_argument("--preds", required=True, help="original prediction jsonl (template)")
    p.add_argument("--samples", required=True, help="sample jsonl (for sentence offsets)")
    p.add_argument("--thresholds", nargs="+", type=float, required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples: list[Sample] = load_jsonl(args.samples, Sample)  # type: ignore[assignment]
    sents_by_sid = {s.sample_id: _build_sents_for(s) for s in samples}

    preds_orig: list[Prediction] = load_jsonl(args.preds, Prediction)  # type: ignore[assignment]
    pred_by_sid = {p.sample_id: p for p in preds_orig}

    # Index debug by (sample_id, stmt_idx)
    debug_by_key: dict[tuple[str, int], dict] = {}
    for line in open(args.debug, encoding="utf-8"):
        e = json.loads(line)
        debug_by_key[(e["sample_id"], int(e["stmt_idx"]))] = e

    for th in args.thresholds:
        th_str = f"{th:.2f}".replace(".", "p")
        out_path = out_dir / f"th{th_str}.preds.jsonl"
        new_preds: list[Prediction] = []
        for sid, pred in pred_by_sid.items():
            sents = sents_by_sid.get(sid, [])
            new_statements = []
            for stmt_idx, st in enumerate(pred.statements):
                key = (sid, stmt_idx)
                if key not in debug_by_key:
                    # statement not in debug (decomposer fallback or same): keep
                    new_statements.append(st)
                    continue
                d = debug_by_key[key]
                # decomposer-empty fallback path keeps LAC-S cites as-is
                if not d.get("atoms"):
                    new_statements.append(st)
                    continue
                new_cites = _refuse_one(st.statement, d, sents, th)
                new_statements.append(st.model_copy(update={"citation": new_cites}))
            new_pred = pred.model_copy(update={"statements": new_statements})
            new_preds.append(new_pred)
        n = dump_jsonl(new_preds, out_path)
        # quick stats
        n_cited = sum(1 for p in new_preds for s in p.statements if s.citation)
        n_total = sum(len(p.statements) for p in new_preds)
        n_cite_spans = sum(len(s.citation) for p in new_preds for s in p.statements)
        print(
            f"threshold={th:.2f}  wrote {n} preds -> {out_path}  "
            f"({n_cited}/{n_total} stmts cited; {n_cite_spans} total cites)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
