"""LongCite-45k / LongBench-Cite loader.

Two related shapes are supported:
  1. Generic permissive QA records (`to_internal_schema`) — for hand-built
     fixtures or future LongBench-Cite-style datasets with explicit
     `citations` fields.
  2. LongCite-45k SFT records (`parse_longcite_45k_record`) — the
     `{prompt, response}` shape from `zai-org/LongCite-45k` on HuggingFace.
     The prompt embeds a sentence-segmented document with `<Cn>` markers
     plus a user query at the end; the response embeds inline citations
     as `<statement>...<cite>[s-e][s-e]...</cite></statement>`.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .schema import Chunk, Citation, Doc, Sample

CHUNK_SIZE = 200  # whitespace-token chunks; cheap, language-agnostic


def chunk_text(doc_id: str, text: str, size: int = CHUNK_SIZE) -> list[Chunk]:
    """Split a document into ~`size`-token chunks (whitespace tokenizer)."""
    if not text:
        return []
    tokens = text.split()
    chunks: list[Chunk] = []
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

    LongBench-Cite-style records can carry citation evidence under several
    keys; we accept the union and normalise. Each citation references one or
    more `chunk_id`s. When raw data only gives sentence indices or character
    spans, we map them onto the closest containing chunk.
    """
    from .schema import Citation  # local import to avoid cycles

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

    # Build a (doc_id, chunk_id) lookup table indexed by chunk index per doc.
    doc_chunk_ids: dict[str, list[str]] = {
        d.doc_id: [c.chunk_id for c in d.chunks] for d in docs
    }
    # Spans for character-based mapping
    doc_chunk_spans: dict[str, list[tuple[int, int, str]]] = {
        d.doc_id: [(c.span[0], c.span[1], c.chunk_id) for c in d.chunks] for d in docs
    }

    out: list[Citation] = []
    for c in cits_raw:
        if isinstance(c, str):
            # Could be a chunk_id directly, or a free-text quote we can't map.
            chunk_ids = [c] if any(c in v for v in doc_chunk_ids.values()) else []
            if chunk_ids:
                out.append(Citation(chunk_ids=chunk_ids))
            continue
        if not isinstance(c, dict):
            continue

        chunk_ids: list[str] = []
        # Direct chunk_id list
        if "chunk_ids" in c and isinstance(c["chunk_ids"], list):
            chunk_ids = [str(x) for x in c["chunk_ids"]]
        elif "chunk_id" in c:
            chunk_ids = [str(c["chunk_id"])]
        # Doc + chunk index
        elif "doc_id" in c and ("chunk_index" in c or "chunk_idx" in c):
            doc_id = str(c["doc_id"])
            idx = int(c.get("chunk_index", c.get("chunk_idx", 0)))
            ids = doc_chunk_ids.get(doc_id, [])
            if 0 <= idx < len(ids):
                chunk_ids = [ids[idx]]
        # Doc + char span → containing chunk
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
    """Map raw HF dataset records → internal `Sample` objects.

    We accept a permissive dict shape so this works against future HF
    dataset versions or local hand-built fixtures.
    """
    samples: list[Sample] = []
    for i, r in enumerate(raw_records):
        sid = str(r.get("id") or r.get("sample_id") or f"s{i}")
        docs_raw = r.get("docs") or r.get("context") or []
        if isinstance(docs_raw, str):
            docs_raw = [{"text": docs_raw}]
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
                    chunks=chunk_text(doc_id, text),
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


def download_longbench_cite(out_dir: str | Path) -> Path:
    """Download LongCite-45k via HF datasets (mirror-friendly).

    The HF Hub is firewalled in mainland China — set ``HF_ENDPOINT=https://hf-mirror.com``
    before calling this function. The current upstream repo is
    ``zai-org/LongCite-45k``; ``THUDM/LongCite-45k`` is the historical alias
    and may also work via the mirror.

    Returns the output path.
    """
    import json as _json

    from datasets import load_dataset  # local import to keep import cheap

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("zai-org/LongCite-45k")
    out_path = out / "longcite_45k.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for split in ds:
            for row in ds[split]:
                row = dict(row)
                row["_split"] = split
                f.write(_json.dumps(row, ensure_ascii=False) + "\n")
    return out_path


# ---------------------------------------------------------------------------
# LongCite-45k SFT-format parser
# ---------------------------------------------------------------------------

# `<C0>` / `<C12>` markers — open-tag style, no closing.
_C_MARK_RE = re.compile(r"<C(\d+)>")
# `<cite>[s1-e1][s2-e2]...</cite>` — citation block inside <statement>.
_CITE_BLOCK_RE = re.compile(r"<cite>([^<]*)</cite>")
_CITE_SPAN_RE = re.compile(r"\[(\d+)-(\d+)\]")
# `<statement>S<cite>...</cite></statement>` — one citing sentence.
_STMT_RE = re.compile(
    r"<statement>(.*?)<cite>([^<]*)</cite></statement>", re.DOTALL
)
# Document body: between `[Document Start]` and `[Document End]` (LongCite uses these).
_DOC_BODY_RE = re.compile(r"\[Document Start\](.*?)\[Document End\]", re.DOTALL)


def _parse_longcite_prompt(prompt: str) -> tuple[str, list[Chunk]]:
    """Split a LongCite-45k prompt into (user_query, sentence_chunks).

    The prompt looks roughly like::

        <instructions>
        [Document Start]
        <C0>sentence 0...<C1>sentence 1...<C2>...
        [Document End]

        <user query at the end>
    """
    body_match = _DOC_BODY_RE.search(prompt)
    if body_match:
        body = body_match.group(1)
        # Anything *after* [Document End] is treated as the user query.
        tail = prompt[body_match.end():].strip()
    else:
        body = prompt
        tail = ""

    # Split on <Cn> markers; the marker indices give us chunk ids.
    parts: list[tuple[int, str]] = []
    last_idx: int | None = None
    cursor = 0
    for m in _C_MARK_RE.finditer(body):
        if last_idx is not None:
            parts.append((last_idx, body[cursor:m.start()].strip()))
        last_idx = int(m.group(1))
        cursor = m.end()
    if last_idx is not None:
        parts.append((last_idx, body[cursor:].strip()))

    chunks = [
        Chunk(chunk_id=f"C{idx}", doc_id="d0", text=text)
        for idx, text in parts
        if text
    ]
    # If no <Cn> markers at all, fall back to one big chunk.
    if not chunks and body.strip():
        chunks = [Chunk(chunk_id="C0", doc_id="d0", text=body.strip())]

    return tail, chunks


def _parse_longcite_response(response: str) -> tuple[str, list[Citation]]:
    """Strip `<statement>/<cite>` markup, return (clean_answer, citations).

    Each `<statement>` becomes one `Citation` whose `chunk_ids` are the union
    of all `[s-e]` ranges expanded into individual `C{n}` ids.
    """
    clean_parts: list[str] = []
    citations: list[Citation] = []
    cursor = 0
    for i, m in enumerate(_STMT_RE.finditer(response)):
        # text between previous match and this <statement> (rare in LongCite)
        clean_parts.append(response[cursor:m.start()])
        stmt_text = m.group(1).strip()
        cite_text = m.group(2)
        clean_parts.append(stmt_text)
        cursor = m.end()

        chunk_ids: list[str] = []
        for sm in _CITE_SPAN_RE.finditer(cite_text):
            s, e = int(sm.group(1)), int(sm.group(2))
            if e < s:
                s, e = e, s
            chunk_ids.extend(f"C{i}" for i in range(s, e + 1))
        # de-dup preserving order
        seen: set[str] = set()
        uniq = [c for c in chunk_ids if not (c in seen or seen.add(c))]
        if uniq:
            citations.append(
                Citation(chunk_ids=uniq, atom_id=f"a{i}", relation="quotation")
            )
    clean_parts.append(response[cursor:])
    clean = "".join(clean_parts).strip()
    # If no <statement> markers, just return the response as-is (no citations).
    return clean, citations


def parse_longcite_45k_record(row: dict[str, Any], sample_id: str) -> Sample:
    """Convert one ``{prompt, response}`` row into a `Sample`."""
    prompt = row.get("prompt", "")
    response = row.get("response", "")
    question, chunks = _parse_longcite_prompt(prompt)
    answer, citations = _parse_longcite_response(response)
    full_text = "".join(c.text for c in chunks)
    doc = Doc(doc_id="d0", title="", text=full_text, chunks=chunks)
    return Sample(
        sample_id=sample_id,
        question=question,
        docs=[doc],
        answer=answer,
        gold_citations=citations,
    )


def load_longcite_45k(path: str | Path, limit: int | None = None) -> list[Sample]:
    """Stream `long.jsonl`, return up to `limit` parsed samples."""
    import json as _json

    out: list[Sample] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                row = _json.loads(line)
            except _json.JSONDecodeError:
                continue
            out.append(parse_longcite_45k_record(row, sample_id=f"lc{i}"))
            if limit is not None and len(out) >= limit:
                break
    return out
