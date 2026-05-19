"""TROVE (ACL 2025) dataset adapter.

Parses rows from `Part4_evaluation_data/{single,multi}_{en,zh}_files.jsonl` into
internal `Sample` records so the D&A pipeline can run against TROVE just like
LongBench-Cite or our paraphrase v2 testset.

Reference: https://github.com/ZNLP/TROVE (Zhu et al., ACL 2025).

TROVE eval row schema (relevant fields):
    {
      "id": "<sample id>",
      "target_id": <int>,
      "target_sent": "<answer sentence>",                # the sentence to attribute
      "prompt_global": "...Candidate Sentence [<doc>-<sent>]: <text>...",
      "prompt_local":  "...Candidate Sentence [<local>]: <text>...",
      "global2local_id": {"<doc>-<sent>": "<local>"},
      "ground_truth_global": {"<doc>-<sent>": "Quotation"|"Compression"|"Inference"|"Negation"},
      "ground_truth_local":  {"<local>": "..."},
      "Candidate Text": [{"Text Address": ..., "Doc_ID": ..., "Original Sentence": [...]}],
      "Candidate Relationship Sets": ["Quotation", "Compression", "Inference"]
    }
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

from src.data.schema import Citation, Chunk, Doc, Sample

# TROVE labels (English) → our internal Relation literal.
# "Negation" is the rare 4th class; we fold it into Inference following
# GenProve's practice (they drop "Other" as ambiguous long-tail).
_RELATION_MAP: dict[str, str] = {
    "Quotation": "quotation",
    "Compression": "compression",
    "Inference": "inference",
    "Negation": "inference",
}

# Pattern for "Candidate Sentence [<doc>-<sent>]: <text>" blocks in prompt_global.
# DocID and SentID are integer; text runs until the next "Candidate Sentence"
# header or end of string.
_CAND_RE = re.compile(
    r"Candidate Sentence \[(\d+)-(\d+)\]:\s*(.+?)(?=\nCandidate Sentence \[|\Z)",
    re.DOTALL,
)


def _parse_candidate_text(row: dict) -> dict[str, str]:
    """Return ``{"<doc>-<sent>": "text"}`` for every candidate in this row.

    Prefers the structured ``Candidate Text`` field; falls back to regex over
    ``prompt_global`` if missing or empty.
    """
    out: dict[str, str] = {}
    cand_text = row.get("Candidate Text") or []
    if cand_text:
        for doc_entry in cand_text:
            doc_id = str(doc_entry.get("Doc_ID", "0"))
            for sent in doc_entry.get("Original Sentence", []) or []:
                sid = str(sent.get("Sent_ID", ""))
                text = sent.get("Critical Sentence", "") or ""
                if sid:
                    out[f"{doc_id}-{sid}"] = text.strip()
    if not out:
        prompt = row.get("prompt_global", "") or ""
        for m in _CAND_RE.finditer(prompt):
            key = f"{m.group(1)}-{m.group(2)}"
            out[key] = m.group(3).strip()
    return out


def parse_trove_record(
    row: dict,
    lang: str = "en",
    scenario: str = "unknown",
    doc_kind: str = "unknown",
) -> Sample:
    """One TROVE eval row → one internal ``Sample``.

    The internal contract:
      - One ``Chunk`` per source sentence with ``chunk_id = "trove::<doc>-<sent>"``
        and ``span = (0, len(text))``. One ``Doc`` per source document.
      - ``Sample.answer`` carries the single target sentence to attribute.
        ``Sample.question`` is empty (TROVE has no separate question field).
      - ``Sample.gold_citations`` holds one ``Citation`` per (doc, sent, relation)
        triple from ``ground_truth_global``. ``relation`` is mapped via
        ``_RELATION_MAP``.
      - ``Sample.meta`` carries dataset/language/scenario/doc_kind + ``difficulty
        = "trove"`` so the unified PRF scorer's ``--bucket-key difficulty`` lands
        TROVE rows in their own bucket (separate from "lbc"/"synonym"/...).
    """
    cand_sents = _parse_candidate_text(row)
    if not cand_sents:
        # Empty candidate pool — still produce a valid Sample so callers can
        # detect and skip it instead of crashing the loader.
        return Sample(
            sample_id=str(row.get("id", "")),
            question="",
            docs=[],
            answer=str(row.get("target_sent", "")),
            gold_citations=[],
            meta={
                "dataset": "trove",
                "language": lang,
                "scenario": scenario,
                "doc_kind": doc_kind,
                "difficulty": "trove",
                "trove_id": row.get("id"),
                "empty_candidates": True,
            },
        )

    # Group chunks by doc_id, sort by sent_id for stable order.
    by_doc: dict[str, list[tuple[int, Chunk]]] = {}
    for key, text in cand_sents.items():
        doc_id, sent_id = key.split("-", 1)
        try:
            sid_int = int(sent_id)
        except ValueError:
            continue
        ch = Chunk(
            chunk_id=f"trove::{doc_id}-{sent_id}",
            doc_id=doc_id,
            text=text,
            span=(0, len(text)),
        )
        by_doc.setdefault(doc_id, []).append((sid_int, ch))

    docs: list[Doc] = []
    for doc_id in sorted(by_doc):
        ordered = [ch for _, ch in sorted(by_doc[doc_id], key=lambda x: x[0])]
        docs.append(
            Doc(
                doc_id=doc_id,
                text=" ".join(ch.text for ch in ordered),
                chunks=ordered,
            )
        )

    gold_raw = row.get("ground_truth_global", {}) or {}
    gold: list[Citation] = []
    for key, rel in gold_raw.items():
        mapped = _RELATION_MAP.get(str(rel))
        if mapped is None:
            # Unknown relation label — skip rather than mis-attributing.
            continue
        gold.append(Citation(chunk_ids=[f"trove::{key}"], relation=mapped))

    return Sample(
        sample_id=str(row.get("id", "")),
        question="",
        docs=docs,
        answer=str(row.get("target_sent", "")),
        gold_citations=gold,
        meta={
            "dataset": "trove",
            "language": lang,
            "scenario": scenario,
            "doc_kind": doc_kind,
            "difficulty": "trove",
            "trove_id": row.get("id"),
            "target_id": row.get("target_id"),
        },
    )


# TROVE distributes evaluation data as 4 files named {doc_kind}_{lang}_files.jsonl.
_FILE_PATTERNS: dict[tuple[str, str], str] = {
    ("single", "en"): "single_en_files.jsonl",
    ("multi", "en"): "multi_en_files.jsonl",
    ("single", "zh"): "single_zh_files.jsonl",
    ("multi", "zh"): "multi_zh_files.jsonl",
}


def load_trove(
    trove_dir: str | Path,
    languages: Iterable[str] = ("en",),
    doc_kinds: Iterable[str] = ("single", "multi"),
) -> list[Sample]:
    """Load every TROVE eval row matching the requested language(s) / doc_kind(s)."""
    trove_dir = Path(trove_dir)
    samples: list[Sample] = []
    for lang in languages:
        for kind in doc_kinds:
            fname = _FILE_PATTERNS.get((kind, lang))
            if fname is None:
                continue
            fpath = trove_dir / fname
            if not fpath.exists():
                continue
            with fpath.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    samples.append(
                        parse_trove_record(row, lang=lang, doc_kind=kind)
                    )
    return samples
