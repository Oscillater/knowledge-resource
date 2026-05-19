"""LongBench-Cite loader.

Main eval set is `LongBench-Cite.json` (1000 records, 44MB) from THUDM/LongCite
GitHub repo path `LongBench-Cite/LongBench-Cite.json`. Schema:

    {query, context, answer, few_shot_scores, dataset, language, idx}

There are no gold citations — the official scorer (`auto_scorer.py`) uses
GPT to grade statement/citation pairs (see `src/eval/llm_judge.py`).

A permissive `to_internal_schema` is also exposed for hand-built fixtures
that *do* carry explicit citation evidence under various keys.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from .schema import Chunk, Citation, Doc, Sample

CHUNK_SIZE = 200  # whitespace-token chunks (en) / characters (zh)


def chunk_text(
    doc_id: str,
    text: str,
    size: int = CHUNK_SIZE,
    *,
    language: str = "en",
) -> list[Chunk]:
    """Split a document into ~`size`-unit chunks.

    For en: whitespace tokens. For zh (or any non-en): characters.
    Chinese has no spaces — splitting on whitespace yields one giant chunk.
    """
    if not text:
        return []

    if language == "zh":
        chunks: list[Chunk] = []
        for i in range(0, len(text), size):
            piece = text[i : i + size]
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::c{i // size}",
                    doc_id=doc_id,
                    text=piece,
                    span=(i, i + len(piece)),
                )
            )
        return chunks

    tokens = text.split()
    chunks = []
    cursor = 0
    for i in range(0, len(tokens), size):
        piece = " ".join(tokens[i : i + size])
        start = text.find(piece, cursor)
        if start < 0:
            start = cursor
        end = start + len(piece)
        chunks.append(
            Chunk(chunk_id=f"{doc_id}::c{i // size}", doc_id=doc_id, text=piece, span=(start, end))
        )
        cursor = end
    return chunks


def _extract_gold_citations(
    r: dict[str, Any], docs: list[Doc]
) -> list["Citation"]:
    """Heuristically map raw HF citation fields → internal `Citation` list.

    Only used by `to_internal_schema` for hand-built fixtures that carry
    explicit citation evidence under various keys.
    """
    cits_raw = (
        r.get("gold_citations")
        or r.get("citations")
        or r.get("cited_chunks")
        or r.get("evidence")
        or r.get("references")
        or []
    )
    if not cits_raw:
        return []

    doc_chunk_ids: dict[str, list[str]] = {
        d.doc_id: [c.chunk_id for c in d.chunks] for d in docs
    }
    doc_chunk_spans: dict[str, list[tuple[int, int, str]]] = {
        d.doc_id: [(c.span[0], c.span[1], c.chunk_id) for c in d.chunks] for d in docs
    }

    out: list[Citation] = []
    for c in cits_raw:
        if isinstance(c, str):
            chunk_ids = [c] if any(c in v for v in doc_chunk_ids.values()) else []
            if chunk_ids:
                out.append(Citation(chunk_ids=chunk_ids))
            continue
        if not isinstance(c, dict):
            continue

        chunk_ids: list[str] = []
        if "chunk_ids" in c and isinstance(c["chunk_ids"], list):
            chunk_ids = [str(x) for x in c["chunk_ids"]]
        elif "chunk_id" in c:
            chunk_ids = [str(c["chunk_id"])]
        elif "doc_id" in c and ("chunk_index" in c or "chunk_idx" in c):
            doc_id = str(c["doc_id"])
            idx = int(c.get("chunk_index", c.get("chunk_idx", 0)))
            ids = doc_chunk_ids.get(doc_id, [])
            if 0 <= idx < len(ids):
                chunk_ids = [ids[idx]]
        elif "doc_id" in c and "span" in c and isinstance(c["span"], (list, tuple)) and len(c["span"]) == 2:
            doc_id = str(c["doc_id"])
            s, e = int(c["span"][0]), int(c["span"][1])
            for cs, ce, cid in doc_chunk_spans.get(doc_id, []):
                if cs <= s < ce or cs < e <= ce:
                    chunk_ids.append(cid)

        if not chunk_ids:
            continue
        relation = c.get("relation") or "quotation"
        if relation not in ("quotation", "compression", "inference"):
            relation = "quotation"
        out.append(
            Citation(
                chunk_ids=chunk_ids,
                atom_id=c.get("atom_id"),
                relation=relation,  # type: ignore[arg-type]
            )
        )
    return out


def to_internal_schema(raw_records: list[dict[str, Any]]) -> list[Sample]:
    """Map permissive raw dict records → `Sample` list (for fixtures)."""
    samples: list[Sample] = []
    for i, r in enumerate(raw_records):
        sid = str(r.get("id") or r.get("sample_id") or f"s{i}")
        docs_raw = r.get("docs") or r.get("context") or []
        if isinstance(docs_raw, str):
            docs_raw = [{"text": docs_raw}]
        language = r.get("language", "en")
        docs: list[Doc] = []
        for j, d in enumerate(docs_raw):
            if isinstance(d, str):
                d = {"text": d}
            doc_id = str(d.get("doc_id") or f"{sid}::d{j}")
            text = d.get("text", "")
            docs.append(
                Doc(
                    doc_id=doc_id,
                    title=d.get("title", ""),
                    text=text,
                    chunks=chunk_text(doc_id, text, language=language),
                )
            )
        samples.append(
            Sample(
                sample_id=sid,
                question=r.get("question", r.get("query", "")),
                docs=docs,
                answer=r.get("answer", ""),
                gold_citations=_extract_gold_citations(r, docs),
            )
        )
    return samples


# ---------------------------------------------------------------------------
# LongBench-Cite parser
# ---------------------------------------------------------------------------


def parse_longbench_cite_record(
    row: dict[str, Any], sample_id: str | None = None
) -> Sample:
    """Convert one LongBench-Cite record into a `Sample`.

    Fields: `query, context, answer, few_shot_scores, dataset, language, idx`.

    `sample_id` defaults to ``f"{dataset}::{idx}"`` so downstream eval can
    aggregate per-dataset by splitting the prefix.
    """
    dataset = row.get("dataset", "unknown")
    idx = row.get("idx", 0)
    sid = sample_id or f"{dataset}::{idx}"
    language = row.get("language", "en")
    context = row.get("context", "") or ""
    chunks = chunk_text("d0", context, language=language)
    doc = Doc(doc_id="d0", title="", text=context, chunks=chunks)
    answer = row.get("answer", "") or ""
    # Some LongBench-Cite entries (e.g. multifieldqa) carry `answer` as a list
    # of acceptable references. Join with " | " for display; the LLM-judge
    # consumes `prediction.statements`, not the gold answer string.
    if isinstance(answer, list):
        answer = " | ".join(str(a) for a in answer)
    return Sample(
        sample_id=sid,
        question=row.get("query", ""),
        docs=[doc],
        answer=answer,
        gold_citations=[],
        meta={
            "idx": idx,
            "dataset": dataset,
            "language": language,
            "few_shot_scores": row.get("few_shot_scores", []) or [],
            "difficulty": "lbc",
        },
    )


def load_longbench_cite(
    path: str | Path,
    limit: int | None = None,
    datasets: Iterable[str] | None = None,
) -> list[Sample]:
    """Load `LongBench-Cite.json` (a JSON array, ~44MB)."""
    p = Path(path)
    rows = json.loads(p.read_text(encoding="utf-8"))
    if datasets is not None:
        ds_set = set(datasets)
        rows = [r for r in rows if r.get("dataset") in ds_set]
    if limit is not None:
        rows = rows[:limit]
    return [parse_longbench_cite_record(r) for r in rows]
