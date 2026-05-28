"""ALCE-ASQA dataset adapter.

Loads `asqa_eval_gtr_top100.json` (Stelmakh et al. 2022, ALCE Gao et al. 2023)
into our internal `Sample` schema so the D&A pipeline (and any other module
reading `Sample` JSONL) can run on it.

VeriCite (arXiv:2510.11394) uses this exact file with `--ndoc 5` (top-5 of
the 100 GTR-retrieved docs per question). We keep the same default so head-
to-head numbers are comparable.

ALCE-ASQA JSON shape (per record):
    {
      "sample_id":   <int>,           # ASQA-original (may be negative)
      "question":    "...",
      "answer":      "<long-form gold reference>",
      "qa_pairs":    [{"context","question","short_answers","wikipage"}, ...],
      "wikipages":   [...],
      "annotations": [{"knowledge","long_answer"}, ...],
      "docs":        [{"id","title","text","score","summary","extraction"}, ×100]
    }

Sample mapping:
  - `sample_id`     → ``f"asqa::{record['sample_id']}"`` (string)
  - `question`      → as-is
  - `docs`          → top-K Docs (K=5 default), `text` is concatenated
                      ``Title: {title}\n{text}`` to match ALCE/VeriCite prompt
                      format; chunks left empty (no pre-split units)
  - `answer`        → first annotations[*].long_answer, falling back to
                      record["answer"]
  - `gold_citations`→ empty (ALCE/ASQA has no chunk-id-level gold; scoring
                      uses NLI judge against `qa_pairs.short_answers` for EM
                      and against `annotations.long_answer` for claim recall)
  - `meta`          → dataset, language, qa_pairs (for downstream EM), top_k
"""

from __future__ import annotations

import json
from pathlib import Path

from src.data.schema import Doc, Sample


_DEFAULT_TOPK = 5


def _doc_text(doc: dict) -> str:
    """Match VeriCite vendor prompt format: title prepended so the LLM sees both."""
    title = (doc.get("title") or "").strip()
    text = (doc.get("text") or "").strip()
    if title:
        return f"Title: {title}\n{text}"
    return text


def parse_asqa_record(record: dict, top_k: int = _DEFAULT_TOPK) -> Sample:
    """Single ALCE-ASQA record → internal Sample.

    The docs slice (top_k) defaults to 5 to match VeriCite vendor's `--ndoc 5`.
    Pass `top_k=100` to retain everything ALCE shipped.
    """
    raw_sid = record.get("sample_id")
    sample_id = f"asqa::{raw_sid}"

    docs_raw = (record.get("docs") or [])[:top_k]
    docs: list[Doc] = []
    for i, d in enumerate(docs_raw):
        # Stable internal doc_id; ALCE doc["id"] is a wikipedia psg_id and may
        # collide across questions, so we prefix with sample_id + slot.
        internal_doc_id = f"{sample_id}::d{i}"
        docs.append(
            Doc(
                doc_id=internal_doc_id,
                title=(d.get("title") or "").strip(),
                text=_doc_text(d),
                chunks=[],
            )
        )

    # Prefer first annotated long_answer; fall back to top-level `answer`.
    answer = ""
    annotations = record.get("annotations") or []
    if annotations:
        answer = (annotations[0].get("long_answer") or "").strip()
    if not answer:
        answer = (record.get("answer") or "").strip()

    qa_pairs = record.get("qa_pairs") or []
    # Flat list of short-answer strings for downstream ALCE-EM scoring.
    short_answers_flat: list[str] = []
    for qa in qa_pairs:
        for sa in qa.get("short_answers", []) or []:
            if sa:
                short_answers_flat.append(sa)

    return Sample(
        sample_id=sample_id,
        question=(record.get("question") or "").strip(),
        docs=docs,
        answer=answer,
        gold_citations=[],
        meta={
            "dataset": "asqa",
            "language": "en",
            "difficulty": "asqa",
            "asqa_sample_id": raw_sid,
            "top_k": top_k,
            "n_docs_available": len(record.get("docs") or []),
            "qa_pairs": qa_pairs,
            "short_answers": short_answers_flat,
            "annotations": annotations,
        },
    )


def load_asqa(
    path: str | Path,
    top_k: int = _DEFAULT_TOPK,
    limit: int | None = None,
) -> list[Sample]:
    """Load ALCE-ASQA JSON (top-level list) into Samples.

    Args:
      path:  path to ``asqa_eval_gtr_top100.json`` (or any same-schema file)
      top_k: docs to keep per question (default 5, matches VeriCite vendor)
      limit: optional first-N truncation; useful for the 200-sample subset
             we use for B7 head-to-head
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(
            f"Expected ALCE-ASQA JSON to be a top-level list, got {type(raw).__name__}"
        )
    if limit is not None:
        raw = raw[:limit]
    return [parse_asqa_record(r, top_k=top_k) for r in raw]
