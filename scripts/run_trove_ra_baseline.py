"""Reproduce TROVE RA baseline (GPT-4o retrieval-augmented prompting).

TROVE paper's RA method = send `prompt_local` (retrieved top-K candidates +
target sentence + classification instruction) + CoT reasoning steps to GPT-4o
in ONE call, parse JSON response into {sent_id: relation} dict.

Key difference from DP (Direct Prompting):
  - DP uses `prompt_global` (ALL candidate sentences, ~18k chars)
  - RA uses `prompt_local` (only RETRIEVED candidates, ~3k chars) + CoT
  - Paper reports: GPT-4o DP ≈ 0.38, GPT-4o RA ≈ 0.49

This script reproduces RA (the stronger one).

Source: `vendor/trove/inference_close_model.py` lines 108-110:
    question = line['prompt_local']
    question = cot_prompt(question)

Usage::

    uv run python scripts/run_trove_ra_baseline.py \\
        --samples data/trove/trove_en50.jsonl \\
        --full-data-dir data/trove/Trove-data/Part4_evaluation_data \\
        --model gpt-4o \\
        --out results/_main_table_runs/exp_T0_trove_ra_gpt4o.preds.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

from src.data.schema import Citation, Prediction, Sample, dump_jsonl, load_jsonl

_RELATION_MAP = {
    "Quotation": "quotation",
    "Compression": "compression",
    "Inference": "inference",
    "Negation": "inference",
}


def _cot_prompt(org_prompt: str) -> str:
    """Add Chain-of-Thought reasoning steps, matching vendor's cot_prompt().

    Source: vendor/trove/inference_close_model.py:66-76
    """
    parts = org_prompt.split("The response format should refer to json format:")
    if len(parts) < 2:
        return org_prompt
    cot_str = """
You can complete the task according to the following steps:
1.Preliminary Screening: first, based on sentence similarity or keywords, find all candidate sentences in [Content] that may be related to the target sentence.
2.Category Determination: then check whether the relationship between each sentence and the preliminary candidate sentences belongs to quotation, compression, inference, negation categories. If so, keep the sentence as a traced candidate result.
3.Check Source Integrity: check if all traced candidate sentences cover the content of target sentence. If not, re-browse the [Content] and recall any missing candidate sentences.
4. Integrate Results: Integrate the above results and list all traced candidate sentences number and their relationships with the target sentence. The response format should refer to json format:
"""
    return parts[0] + cot_str + parts[1]


def _load_full_trove_rows(full_data_dir: str, subset_samples: list[Sample]) -> dict[tuple, dict]:
    """Match our 50-sample subset back to original TROVE rows (which have prompt_global)."""
    subset_keys = set()
    for s in subset_samples:
        meta = s.meta or {}
        key = (str(meta.get("trove_id", "")), str(meta.get("target_id", "")))
        subset_keys.add(key)

    matched: dict[tuple, dict] = {}
    for f in sorted(glob.glob(os.path.join(full_data_dir, "*en*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            row = json.loads(line)
            key = (str(row.get("id", "")), str(row.get("target_id", "")))
            if key in subset_keys:
                matched[key] = row
    return matched


def _call_gpt4o(prompt: str, model: str, api_key: str, base_url: str) -> str:
    """Single GPT-4o call."""
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=512,
        temperature=0.0,
    )
    return resp.choices[0].message.content or ""


def _parse_response(text: str) -> dict[str, str]:
    """Parse LLM response into {sent_id: relation}.

    GPT-4o typically outputs JSON in ```json...``` fences or with leading text.
    We extract the JSON array, parse it, and map to {sent_id: relation}.
    Falls back to vendor's fetch_result if available.
    """
    import re

    if not text or not text.strip():
        return {}

    # Try to extract JSON from markdown fences first
    json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
    if json_match:
        text_to_parse = json_match.group(1).strip()
    else:
        # Try to find a JSON array directly
        arr_match = re.search(r'\[.*\]', text, re.DOTALL)
        if arr_match:
            text_to_parse = arr_match.group(0)
        else:
            text_to_parse = text.strip()

    try:
        data = json.loads(text_to_parse)
    except (json.JSONDecodeError, ValueError):
        # Last resort: try vendor's fetch_result which has more heuristics
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vendor" / "trove"))
            import types as _types
            for mod in ("jsonlines",):
                if mod not in sys.modules:
                    sys.modules[mod] = _types.ModuleType(mod)
            try:
                import json_repair
            except ImportError:
                json_repair = _types.ModuleType("json_repair")
                json_repair.repair_json = lambda s: s
                sys.modules["json_repair"] = json_repair
            from metrics import fetch_result
            sys.path.pop(0)
            return fetch_result(text)
        except Exception:
            return {}

    # data should be a list of {Candidate Sentence: X, Relationship: Y}
    result: dict[str, str] = {}
    if not isinstance(data, list):
        return result
    for item in data:
        if not isinstance(item, dict):
            continue
        # TROVE format: "Candidate Sentence" can be int, str, or list
        sents = item.get("Candidate Sentence") or item.get("candidate_sentence") or item.get("Candidate sentence")
        rel = item.get("Relationship") or item.get("relationship") or ""
        # Normalize relation
        rel_clean = ""
        for known in ("Quotation", "Compression", "Inference", "Negation"):
            if known.lower() in str(rel).lower():
                rel_clean = known
                break
        if not rel_clean:
            rel_clean = "Compression"  # default fallback

        if isinstance(sents, list):
            for s in sents:
                sid = str(s).strip()
                if sid.replace("-", "").isdigit() or "-" in sid:
                    result[sid] = rel_clean
        elif isinstance(sents, (int, str)):
            sid = str(sents).strip()
            if sid.replace("-", "").isdigit() or "-" in sid:
                result[sid] = rel_clean

    return result


def _to_prediction(sample: Sample, result_dict: dict[str, str], raw_response: str,
                   local_to_global: dict[str, str] | None = None) -> Prediction:
    """Convert {local_sent_id: relation} to our Prediction schema.

    prompt_local uses LOCAL sequential IDs (1, 2, 3...) but our gold uses
    GLOBAL IDs (0-3, 1-7...). Must convert via global2local_id mapping (inverted).
    """
    pred_cites: list[Citation] = []
    for sent_id, rel_str in result_dict.items():
        relation = _RELATION_MAP.get(rel_str, "quotation")
        # Convert local ID → global ID using the inverted mapping
        if local_to_global and sent_id in local_to_global:
            global_id = local_to_global[sent_id]
        else:
            global_id = sent_id  # fallback: use as-is (might not match gold)
        chunk_id = f"trove::{global_id}"
        pred_cites.append(Citation(chunk_ids=[chunk_id], relation=relation))

    return Prediction(
        sample_id=sample.sample_id,
        idx=int(sample.meta.get("target_id", 0)),
        dataset="trove",
        query="",
        answer=sample.answer,
        prediction=raw_response,
        statements=[],
        predicted_citations=pred_cites,
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", required=True, help="Our trove_en50.jsonl (Sample schema)")
    p.add_argument("--full-data-dir", default="data/trove/Trove-data/Part4_evaluation_data",
                   help="Dir containing original single_en_files.jsonl + multi_en_files.jsonl")
    p.add_argument("--model", default="gpt-4o", help="LLM model name")
    p.add_argument("--out", required=True, help="Output Prediction JSONL")
    p.add_argument("--sleep", type=float, default=1.0, help="Sleep between API calls")
    args = p.parse_args()

    api_key = os.environ.get("YUNWU_API_KEY") or os.environ.get("OPENAI_API_KEY")
    base_url = os.environ.get("YUNWU_BASE_URL")
    if not api_key:
        print("ERROR: set YUNWU_API_KEY or OPENAI_API_KEY", file=sys.stderr)
        return 1

    samples: list[Sample] = load_jsonl(args.samples, Sample)
    print(f"[load] {len(samples)} samples from {args.samples}", file=sys.stderr)

    full_rows = _load_full_trove_rows(args.full_data_dir, samples)
    print(f"[match] {len(full_rows)} matched to full data with prompt_global", file=sys.stderr)

    preds: list[Prediction] = []
    n_empty = 0
    for i, s in enumerate(samples):
        meta = s.meta or {}
        key = (str(meta.get("trove_id", "")), str(meta.get("target_id", "")))
        full_row = full_rows.get(key)
        if not full_row or not full_row.get("prompt_local"):
            print(f"  [{i}] skip: no prompt_local for {key}", file=sys.stderr)
            preds.append(_to_prediction(s, {}, ""))
            n_empty += 1
            continue

        prompt = _cot_prompt(full_row["prompt_local"])

        # Build local→global ID mapping (invert global2local_id)
        g2l = full_row.get("global2local_id", {})
        local_to_global = {str(v): str(k) for k, v in g2l.items()}

        try:
            raw = _call_gpt4o(prompt, args.model, api_key, base_url)
        except Exception as e:
            print(f"  [{i}] API error: {e}", file=sys.stderr)
            raw = ""

        result_dict = _parse_response(raw) if raw else {}
        preds.append(_to_prediction(s, result_dict, raw, local_to_global=local_to_global))

        status = f"matched {len(result_dict)} cites" if result_dict else "EMPTY"
        print(f"  [{i}/{len(samples)}] {s.sample_id} → {status}", file=sys.stderr)

        if args.sleep > 0:
            time.sleep(args.sleep)

    n_written = dump_jsonl(preds, args.out)
    print(f"\n[ok] wrote {n_written} preds → {args.out} (empty: {n_empty})", file=sys.stderr)
    print(f"[next] python scripts/run_trove_official.py --preds {args.out} "
          f"--gold {args.samples} --out <score.json>", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
