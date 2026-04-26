"""LongBench-Cite loader.

In L1 we only need a stub — the actual download requires HuggingFace network
and is gated to S 轨 / API budget. The function signatures are stable so
callers don't change when the real download wires in.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .schema import Chunk, Doc, Sample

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
                gold_citations=[],  # raw -> citations mapping deferred
            )
        )
    return samples


def download_longbench_cite(out_dir: str | Path) -> Path:
    """Download LongBench-Cite via HF datasets, save raw JSONL to `out_dir`.

    Network gated — call only when you have HF access. Returns the output path.
    """
    from datasets import load_dataset  # local import to keep import cheap

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("THUDM/LongBench-Cite")
    out_path = out / "longbench_cite.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for split in ds:
            for row in ds[split]:
                row = dict(row)
                row["_split"] = split
                f.write(__import__("json").dumps(row, ensure_ascii=False) + "\n")
    return out_path
