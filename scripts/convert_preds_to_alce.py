"""Convert our ASQA preds to ALCE eval.py format for fair comparison with VeriCite.

ALCE format: JSON with {"data": [{question, output, docs: [{title, text}]}]}
- `output` has inline `[N]` citations (1-indexed doc slot)
- `docs` is the list of top-k passages

Our preds have `statements` with per-statement `citation` (CitationSpan) and
`predicted_citations` with `chunk_ids` like `sent::0`, `sent::1`...

The mapping: `sent::N` → which doc? We concatenate all docs by order, split by
punctuation (same as pipeline), then sent index N maps to whichever doc's text
range it falls in.

Usage:
    python scripts/convert_preds_to_alce.py \
        --preds results/_main_table_runs/exp_block_dna_asqa200.preds.jsonl \
        --samples data/asqa/asqa_first200_samples.jsonl \
        --out results/_main_table_runs/exp_block_dna_asqa200.alce.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils.text_split import text_split_by_punctuation


def build_sent_to_doc_map(docs: list[dict]) -> dict[int, int]:
    """Map sentence index → doc index (0-based).

    Concatenate all doc texts, split by punctuation (same as pipeline),
    then assign each sent to the doc whose character range contains it.
    """
    full_text = ""
    doc_ranges: list[tuple[int, int]] = []  # (start_char, end_char) per doc
    for d in docs:
        start = len(full_text)
        full_text += d["text"]
        doc_ranges.append((start, len(full_text)))

    sents = text_split_by_punctuation(full_text, return_dict=True)
    sent_to_doc: dict[int, int] = {}
    for s_idx, s in enumerate(sents):
        s_start = s["start_idx"]
        for doc_idx, (ds, de) in enumerate(doc_ranges):
            if ds <= s_start < de:
                sent_to_doc[s_idx] = doc_idx
                break
        else:
            sent_to_doc[s_idx] = len(docs) - 1
    return sent_to_doc


def convert(preds_path: Path, samples_path: Path) -> list[dict]:
    """Convert preds + samples → ALCE format list."""
    # Load samples indexed by sample_id
    samples_by_id: dict[str, dict] = {}
    with open(samples_path) as f:
        for line in f:
            s = json.loads(line)
            samples_by_id[s["sample_id"]] = s

    results: list[dict] = []
    with open(preds_path) as f:
        for line in f:
            pred = json.loads(line)
            sid = pred["sample_id"]
            sample = samples_by_id.get(sid)
            if not sample:
                continue

            docs = sample.get("docs", [])
            sent_to_doc = build_sent_to_doc_map(docs)

            # For each statement, find which docs are cited
            output_parts: list[str] = []
            for st in pred.get("statements", []):
                stmt_text = st.get("statement", "")
                # Find cited doc indices for this statement
                cited_docs: set[int] = set()
                for cite in st.get("citation", []):
                    # cite has st_sent which is a sent index
                    st_sent = cite.get("st_sent", -1)
                    if st_sent in sent_to_doc:
                        cited_docs.add(sent_to_doc[st_sent])

                # Also check predicted_citations chunk_ids
                # But those are per-prediction, not per-statement.
                # Use per-statement citation spans instead.

                # Build output string: statement + [N] markers
                cite_str = "".join(f"[{d+1}]" for d in sorted(cited_docs))
                output_parts.append(f"{stmt_text} {cite_str}".strip())

            output = " ".join(output_parts)

            # Build ALCE docs format
            alce_docs = []
            for d in docs:
                alce_docs.append({
                    "title": d.get("title", ""),
                    "text": d["text"],
                })

            results.append({
                "question": pred.get("query", ""),
                "output": output,
                "docs": alce_docs,
                "answer": sample.get("answer", []),
                "qa_pairs": sample.get("qa_pairs", []),
            })

    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preds", required=True, help="Our prediction JSONL")
    p.add_argument("--samples", required=True, help="ASQA samples JSONL")
    p.add_argument("--out", required=True, help="Output ALCE JSON")
    args = p.parse_args()

    data = convert(Path(args.preds), Path(args.samples))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"data": data}, f, ensure_ascii=False)
    print(f"Converted {len(data)} items → {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
