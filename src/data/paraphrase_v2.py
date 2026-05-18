"""LBC paraphrase test set v2 — multi-chunk + LBC-real-source + Gemini paraphrase.

Builds on the LAC-S baseline cite ranges from `results/yunwu1120_lacs_50.preds.jsonl`:
for each LBC sample, pick the longest LAC-S statement-cite range as the source,
ask Gemini-3.1-Pro (via copilot localhost:4141) to paraphrase under one of three
difficulty buckets (synonym/compress/inference, 15:15:20 random split, seed=42),
and emit a `Sample` whose `answer` is the paraphrase, `gold_citations.chunk_ids`
points to the source chunk_ids, and `docs` keeps the original LBC chunks intact
so post-hoc baselines must select from a 19-908-chunk haystack.

LAC-S is **not evaluable** on this set (answer is external, no `<cite>` tags)
— that is intentional. The set exists to compare D&A vs post-LC-S vs BM25/BGE
on the *paraphrase robustness* axis where LAC-S structurally cannot play.

CLI::

    uv run --no-sync python -m src.data.paraphrase_v2 \\
        --lbc data/longbench_cite/lbc_chat_full50.jsonl \\
        --lacs results/yunwu1120_lacs_50.preds.jsonl \\
        --out data/paraphrase_v2/lbc_paraphrase_50.jsonl \\
        --seed 42
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path
from typing import Literal

from src.data.schema import (
    Citation,
    Prediction,
    Sample,
    dump_jsonl,
    load_jsonl,
)

Difficulty = Literal["synonym", "compress", "inference"]

# 14 + 14 + 17 = 45  (after dropping 5 LBC samples whose LAC-S cites are all <50 chars)
DIFFICULTY_QUOTA: dict[Difficulty, int] = {
    "synonym": 14,
    "compress": 14,
    "inference": 17,
}

PROMPT_SYNONYM = """Rewrite the following text using synonyms and varied sentence structures. Strictly preserve all facts, numbers, names, and dates—do not add or remove any information. Do not introduce external knowledge. Output ONLY the rewritten text, nothing else.

Text:
{source}"""

PROMPT_COMPRESS = """Summarize the key facts of the following text into 1-3 concise sentences. Strictly use only information present in the source; do not add background knowledge or commentary. Preserve all numerical values, names, and dates exactly. Output ONLY the summary, nothing else.

Text:
{source}"""

PROMPT_INFERENCE = """Read the following text and write 1-2 sentences that state a logical inference grounded ONLY in the source. The inference should require combining or reasoning over multiple facts in the source. Do not state facts verbatim; the answer should be a derived conclusion that a reader cannot reach without the source. Do not introduce external knowledge. Output ONLY the inference, nothing else.

Text:
{source}"""

PROMPTS: dict[Difficulty, str] = {
    "synonym": PROMPT_SYNONYM,
    "compress": PROMPT_COMPRESS,
    "inference": PROMPT_INFERENCE,
}


def _allocate_difficulties(sample_ids: list[str], seed: int = 42) -> dict[str, Difficulty]:
    """Random shuffle then slice by quota. Deterministic given seed."""
    if sum(DIFFICULTY_QUOTA.values()) != len(sample_ids):
        raise ValueError(
            f"quota sum {sum(DIFFICULTY_QUOTA.values())} != n_samples {len(sample_ids)}"
        )
    rng = random.Random(seed)
    shuffled = sample_ids.copy()
    rng.shuffle(shuffled)
    out: dict[str, Difficulty] = {}
    cursor = 0
    for diff, n in DIFFICULTY_QUOTA.items():
        for sid in shuffled[cursor : cursor + n]:
            out[sid] = diff
        cursor += n
    return out


def _pick_source(pred: Prediction, min_chars: int = 50) -> tuple[int, int, int, int, str] | None:
    """Pick the longest cite range across all statements; return
    (st_sent, ed_sent, start_char, end_char, text).

    Skips cites whose `cite` text is shorter than `min_chars` (LBC sentence-level
    cite ranges can be near-empty, e.g. just ". "). Falls back to None if nothing
    qualifies after filtering.
    """
    best: tuple[int, int, int, int, str] | None = None
    best_span = -1
    for st in pred.statements:
        for c in st.citation:
            text = (c.cite or "").strip()
            if len(text) < min_chars:
                continue
            span = c.ed_sent - c.st_sent + 1
            if span > best_span:
                best = (c.st_sent, c.ed_sent, c.start_char, c.end_char, c.cite)
                best_span = span
    return best


def _call_gemini(prompt: str, model: str = "gemini-3.1-pro-preview", max_tokens: int = 4000) -> str:
    """Call copilot's gemini endpoint. Reasoning-heavy model, needs large max_tokens."""
    from openai import OpenAI

    client = OpenAI(
        api_key=os.environ.get("COPILOT_API_KEY", "copilot"),
        base_url=os.environ.get("COPILOT_BASE_URL", "http://localhost:4141/v1"),
        timeout=120.0,
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_tokens=max_tokens,
    )
    return (resp.choices[0].message.content or "").strip()


def _chunk_ids_for_char_range(sample: Sample, start_char: int, end_char: int) -> list[str]:
    """Map a char range [start_char, end_char) to the LBC paragraph chunk_ids
    whose `span` overlaps this range. LBC sentence-level cite ranges can span
    multiple paragraph chunks, so this returns a list."""
    if not sample.docs:
        return []
    chunks = sample.docs[0].chunks
    out: list[str] = []
    for c in chunks:
        cs, ce = c.span
        # half-open overlap
        if cs < end_char and start_char < ce:
            out.append(c.chunk_id)
    return out


def build(
    lbc_path: Path,
    lacs_path: Path,
    out_path: Path,
    seed: int = 42,
    model: str = "gemini-3.1-pro-preview",
    spot_check: int = 0,
) -> int:
    """Build the paraphrase v2 testset. Returns number of samples written."""
    samples: list[Sample] = load_jsonl(lbc_path, Sample)  # type: ignore[assignment]
    preds_list = load_jsonl(lacs_path, Prediction)
    preds: dict[str, Prediction] = {p.sample_id: p for p in preds_list}  # type: ignore[union-attr]

    # First pass: filter samples that have a usable LAC-S source. Difficulty
    # allocation runs only on the survivors so the quota matches exactly.
    pre_skipped: list[str] = []
    eligible: list[tuple[Sample, tuple[int, int, str]]] = []
    for s in samples:
        pred = preds.get(s.sample_id)
        if pred is None:
            pre_skipped.append(f"{s.sample_id}: no LAC-S pred")
            continue
        picked = _pick_source(pred)
        if picked is None:
            pre_skipped.append(f"{s.sample_id}: no cite ≥50 chars")
            continue
        eligible.append((s, picked))

    if len(eligible) != sum(DIFFICULTY_QUOTA.values()):
        raise ValueError(
            f"Eligible samples = {len(eligible)}, expected {sum(DIFFICULTY_QUOTA.values())}. "
            f"Adjust DIFFICULTY_QUOTA. Pre-skipped:\n  " + "\n  ".join(pre_skipped)
        )

    diff_assign = _allocate_difficulties([s.sample_id for s, _ in eligible], seed=seed)

    out_samples: list[Sample] = []
    skipped: list[str] = list(pre_skipped)
    for s, picked in eligible:
        st_sent, ed_sent, start_char, end_char, source_text = picked

        diff = diff_assign[s.sample_id]
        prompt = PROMPTS[diff].format(source=source_text)
        try:
            paraphrased = _call_gemini(prompt, model=model)
        except Exception as e:  # noqa: BLE001
            skipped.append(f"{s.sample_id}: gemini error {e}")
            continue
        if not paraphrased:
            skipped.append(f"{s.sample_id}: empty paraphrase")
            continue

        chunk_ids = _chunk_ids_for_char_range(s, start_char, end_char)
        gold_cite = Citation(chunk_ids=chunk_ids, relation=("compression" if diff == "compress" else "inference" if diff == "inference" else "quotation"))

        new_sample = Sample(
            sample_id=f"paraphrase::{s.sample_id}::{diff}",
            question=s.question,
            docs=s.docs,
            answer=paraphrased,
            gold_citations=[gold_cite],
            meta={
                "source_lbc_id": s.sample_id,
                "difficulty": diff,
                "source_st_sent": st_sent,
                "source_ed_sent": ed_sent,
                "source_start_char": start_char,
                "source_end_char": end_char,
                "source_text": source_text,
                "paraphrase_model": model,
            },
        )
        out_samples.append(new_sample)
        print(f"  [{diff:>10}] {s.sample_id} → {len(paraphrased)} chars (source {st_sent}-{ed_sent}, gold chunks {len(chunk_ids)})")

    n = dump_jsonl(out_samples, out_path)
    print(f"\n[ok] wrote {n} samples to {out_path}")
    if skipped:
        print(f"⚠ skipped {len(skipped)}:")
        for s in skipped:
            print(f"    {s}")

    if spot_check > 0:
        print(f"\n[spot check] first {spot_check} samples:\n")
        for s in out_samples[:spot_check]:
            print(f"--- {s.sample_id} ({s.meta['difficulty']}) ---")
            print(f"q: {s.question[:120]}")
            print(f"source [{s.meta['source_st_sent']}-{s.meta['source_ed_sent']}]: {s.meta['source_text'][:200]}")
            print(f"paraphrase: {s.answer[:200]}")
            print(f"gold chunk_ids: {s.gold_citations[0].chunk_ids}")
            print()

    return n


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lbc", required=True, help="LBC sample JSONL")
    p.add_argument("--lacs", required=True, help="LAC-S preds JSONL with cite ranges")
    p.add_argument("--out", required=True, help="output Sample JSONL")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", default="gemini-3.1-pro-preview")
    p.add_argument("--spot-check", type=int, default=3, help="print first N as spot check")
    args = p.parse_args()
    return 0 if build(Path(args.lbc), Path(args.lacs), Path(args.out), seed=args.seed, model=args.model, spot_check=args.spot_check) > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
