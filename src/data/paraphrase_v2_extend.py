"""Extend the inference difficulty bucket of an existing paraphrase_v2 testset
by picking ADDITIONAL cite ranges from the same LBC samples and asking
gemini-3.1-pro-preview to paraphrase them with the inference prompt.

Each LBC sample contributes 1 source in the original 45-sample testset; here
we add up to N more inference samples per LBC sample until the target inference
count is reached.

Usage:
    uv run --no-sync python -m src.data.paraphrase_v2_extend \\
        --base data/paraphrase_v2/lbc_paraphrase_45.jsonl \\
        --lbc data/longbench_cite/lbc_chat_full50.jsonl \\
        --lacs results/yunwu1120_lacs_50.preds.jsonl \\
        --extend-inference 13 \\
        --out data/paraphrase_v2/lbc_paraphrase_58.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.data.paraphrase_v2 import PROMPTS, _call_gemini
from src.data.schema import Citation, Prediction, Sample, dump_jsonl, load_jsonl
from src.utils.text_split import text_split_by_punctuation


def _all_eligible_cites(pred: Prediction, min_chars: int = 50, max_span: int = 10) -> list[tuple[int, int, int, int, str]]:
    """Return all unique cite ranges in pred.statements that pass min_chars and
    max_span filters. Ordered by span length descending."""
    seen: set[tuple[int, int]] = set()
    out: list[tuple[int, int, int, int, str]] = []
    for st in pred.statements:
        for c in st.citation:
            text = (c.cite or "").strip()
            span = c.ed_sent - c.st_sent + 1
            if len(text) < min_chars or span > max_span:
                continue
            key = (c.st_sent, c.ed_sent)
            if key in seen:
                continue
            seen.add(key)
            out.append((c.st_sent, c.ed_sent, c.start_char, c.end_char, c.cite))
    out.sort(key=lambda x: -(x[1] - x[0] + 1))
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True, help="existing 45-sample jsonl")
    p.add_argument("--lbc", required=True)
    p.add_argument("--lacs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--extend-inference", type=int, required=True,
                   help="how many additional inference samples to add")
    p.add_argument("--model", default="gemini-3.1-pro-preview")
    p.add_argument("--max-per-lbc", type=int, default=3,
                   help="max additional samples per LBC sample (avoid same-sample correlation)")
    args = p.parse_args()

    base_samples = load_jsonl(args.base, Sample)
    lbc_samples = {s.sample_id: s for s in load_jsonl(args.lbc, Sample)}
    preds = {p.sample_id: p for p in load_jsonl(args.lacs, Prediction)}

    # Inventory: which (lbc_id, st_sent, ed_sent) triples are already used?
    used: set[tuple[str, int, int]] = set()
    for s in base_samples:
        if s.meta.get("source_lbc_id"):
            used.add((s.meta["source_lbc_id"], s.meta["source_st_sent"], s.meta["source_ed_sent"]))

    # Find candidate (lbc_id, cite_range) pairs not yet used.
    candidates: list[dict] = []
    per_lbc_count: dict[str, int] = {}
    for lbc_id, lbc_sample in lbc_samples.items():
        if lbc_id not in preds:
            continue
        eligible = _all_eligible_cites(preds[lbc_id])
        for st_sent, ed_sent, st_char, ed_char, cite_text in eligible:
            if (lbc_id, st_sent, ed_sent) in used:
                continue
            if per_lbc_count.get(lbc_id, 0) >= args.max_per_lbc:
                continue
            candidates.append({
                "lbc_id": lbc_id,
                "st_sent": st_sent, "ed_sent": ed_sent,
                "st_char": st_char, "ed_char": ed_char,
                "cite_text": cite_text,
                "lbc_sample": lbc_sample,
            })
            per_lbc_count[lbc_id] = per_lbc_count.get(lbc_id, 0) + 1

    print(f"available candidate cite ranges (not yet used, ≤{args.max_per_lbc} per LBC): {len(candidates)}")
    if len(candidates) < args.extend_inference:
        print(f"⚠ only {len(candidates)} available, requested {args.extend_inference}")

    # Pick the first N (already span-sorted desc within each LBC sample).
    picks = candidates[: args.extend_inference]

    # Re-chunk LBC docs to sentence-level for output (matches original 45-set format)
    def _sentence_chunks(doc):
        from src.data.schema import Chunk
        sents = text_split_by_punctuation(doc.text, return_dict=True)
        chunks = []
        for i, sd in enumerate(sents):
            end = sents[i+1]['start_idx'] if i+1 < len(sents) else len(doc.text)
            chunks.append(Chunk(
                chunk_id=f"sent::{i}", doc_id=doc.doc_id,
                text=doc.text[sd['start_idx']:end], span=(sd['start_idx'], end)))
        return chunks

    new_samples: list[Sample] = []
    for k, pick in enumerate(picks):
        lbc = pick["lbc_sample"]
        prompt = PROMPTS["inference"].format(source=pick["cite_text"])
        try:
            paraphrase = _call_gemini(prompt, model=args.model)
        except Exception as e:
            print(f"  [{k+1}/{len(picks)}] {pick['lbc_id']} GEMINI ERROR: {e}")
            continue
        if not paraphrase.strip():
            print(f"  [{k+1}/{len(picks)}] {pick['lbc_id']} empty paraphrase, skip")
            continue

        # Re-chunk
        new_chunks = _sentence_chunks(lbc.docs[0])
        new_lbc = Sample(**lbc.model_dump())
        new_lbc.docs[0].chunks = new_chunks

        gold_ids = [f"sent::{i}" for i in range(pick["st_sent"], pick["ed_sent"] + 1)]
        sid_suffix = f"v{2 + k}"  # v2, v3, ... per pick
        new_sample = Sample(
            sample_id=f"paraphrase::{pick['lbc_id']}::inference::{sid_suffix}",
            question=lbc.question,
            docs=new_lbc.docs,
            answer=paraphrase,
            gold_citations=[Citation(chunk_ids=gold_ids, relation="inference")],
            meta={
                "source_lbc_id": pick["lbc_id"],
                "difficulty": "inference",
                "source_st_sent": pick["st_sent"],
                "source_ed_sent": pick["ed_sent"],
                "source_start_char": pick["st_char"],
                "source_end_char": pick["ed_char"],
                "source_text": pick["cite_text"],
                "paraphrase_model": args.model,
                "extension_idx": k,
            },
        )
        new_samples.append(new_sample)
        print(f"  [{k+1}/{len(picks)}] {pick['lbc_id']} sent={pick['st_sent']}-{pick['ed_sent']} → {len(paraphrase)} chars (gold {len(gold_ids)} chunks)")

    # Concatenate base + new, write out
    out = list(base_samples) + new_samples
    n = dump_jsonl(out, args.out)
    print(f"\n[ok] wrote {n} samples to {args.out}  (base {len(base_samples)} + new {len(new_samples)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
