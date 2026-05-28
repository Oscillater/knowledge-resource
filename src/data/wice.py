"""WiCE (EMNLP 2023) dataset adapter.

Parses rows from `data/entailment_retrieval/{claim,subclaim}/{dev,test,train}.jsonl`
into internal `Sample` records so the D&A pipeline can run against WiCE.

Reference: Kamoi et al., "WiCE: Real-World Entailment for Claims in Wikipedia",
EMNLP 2023, arXiv:2303.01432. Repo: https://github.com/ryokamoi/wice.

WiCE eval row schema (subclaim split):
    {
      "claim": "<target sentence to attribute>",
      "evidence": ["sent 0", "sent 1", ...],          # candidate sentence pool
      "supporting_sentences": [[8, 29], [2, 29], ...], # list of equivalent gold sets
      "label": "supported" | "partially_supported" | "not_supported",
      "meta": {"id": "...", "claim_title": "...", "claim_section": "...",
               "claim_context": "..."}
    }

Key WiCE-specific characteristics:
- ``supporting_sentences`` is a LIST OF EQUIVALENT GOLD SETS (different
  annotators may pick different but equally-valid sentence combinations).
  Evaluation uses ``max F1 over gold sets`` per the paper.
- ``not_supported`` samples have ``supporting_sentences == [[]]`` and serve
  as zero-cite negative examples (tests adaptive cite count).
- ``evidence`` may start with metadata lines like ``(meta data) TITLE: ...``;
  we keep them as candidate chunks but they rarely match gold.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Iterable

from src.data.schema import Chunk, Citation, Doc, Sample


def parse_wice_row(row: dict, split: str = "subclaim") -> Sample:
    """One WiCE eval row → one internal ``Sample``.

    Each evidence sentence becomes a single Chunk with id ``wice::sent::<idx>``.
    Gold citations are flattened over the union of equivalent gold sets — the
    score-time max-over-groups logic lives in the scorer, not here. Adapter
    stashes the raw groups in ``meta["wice_gold_groups"]`` so the scorer can
    reconstruct them.
    """
    claim = row.get("claim", "") or ""
    evidence = row.get("evidence", []) or []
    label = row.get("label", "")
    meta_in = row.get("meta", {}) or {}
    raw_groups = row.get("supporting_sentences", []) or []

    # supporting_sentences may be list of lists (Python lists) OR list of
    # str-repr-lists like '[15]'. Normalize to list[list[int]].
    gold_groups: list[list[int]] = []
    for grp in raw_groups:
        if isinstance(grp, str):
            try:
                grp = json.loads(grp)
            except (json.JSONDecodeError, ValueError):
                continue
        if isinstance(grp, list):
            gold_groups.append([int(x) for x in grp if isinstance(x, (int, str)) and str(x).lstrip("-").isdigit()])

    # Build sentence-level chunks. One doc per WiCE row.
    chunks = [
        Chunk(
            chunk_id=f"wice::sent::{i}",
            doc_id="d0",
            text=str(s),
            span=(0, len(str(s))),
        )
        for i, s in enumerate(evidence)
    ]
    doc = Doc(
        doc_id="d0",
        title=str(meta_in.get("claim_title", "")),
        text=" ".join(str(s) for s in evidence),
        chunks=chunks,
    )

    # Flat union for the legacy PRF scorer + relation defaults; the WiCE-aware
    # scorer reads `meta["wice_gold_groups"]` directly.
    union_idx: set[int] = set()
    for grp in gold_groups:
        union_idx.update(grp)
    gold_citations = [
        Citation(chunk_ids=[f"wice::sent::{i}"], relation="quotation")
        for i in sorted(union_idx)
    ]

    return Sample(
        sample_id=str(meta_in.get("id", "")),
        question=str(meta_in.get("claim_context", ""))[:1000],  # context as "query"
        docs=[doc],
        answer=claim,  # the subclaim is the sentence to attribute
        gold_citations=gold_citations,
        meta={
            "dataset": "wice",
            "split": split,
            "difficulty": f"wice_{label}",  # so by-bucket scorer separates supported / not_supported
            "wice_label": label,
            "wice_gold_groups": gold_groups,  # consumed by max-over-groups scorer
            "claim_title": str(meta_in.get("claim_title", "")),
            "claim_section": str(meta_in.get("claim_section", "")),
            "wice_id": meta_in.get("id"),
        },
    )


def load_wice(path: str | Path, split: str = "subclaim") -> list[Sample]:
    """Load every WiCE row from a single JSONL file."""
    samples: list[Sample] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            samples.append(parse_wice_row(json.loads(line), split=split))
    return samples


def stratified_subset(
    samples: list[Sample],
    n: int,
    seed: int = 17,
    label_quotas: dict[str, float] | None = None,
) -> list[Sample]:
    """Random subset with optional label stratification.

    Default quotas mirror the natural WiCE dev distribution (≈55% supported,
    26% not_supported, 18% partially_supported) so the subset is representative.
    """
    rng = random.Random(seed)
    if label_quotas is None:
        return rng.sample(samples, min(n, len(samples)))

    by_label: dict[str, list[Sample]] = {}
    for s in samples:
        by_label.setdefault(str(s.meta.get("wice_label", "")), []).append(s)
    out: list[Sample] = []
    for label, frac in label_quotas.items():
        pool = by_label.get(label, [])
        take = min(int(round(n * frac)), len(pool))
        out.extend(rng.sample(pool, take))
    rng.shuffle(out)
    return out
