"""Unified pydantic schemas for the D&A pipeline.

All modules — retrieval, generation, decomposition, scoring, evaluation —
must read/write these types so that Mock and real implementations are
interchangeable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Literal

from pydantic import BaseModel, Field

Relation = Literal["quotation", "compression", "inference"]


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    span: tuple[int, int] = (0, 0)  # char offsets in the parent doc


class Doc(BaseModel):
    doc_id: str
    title: str = ""
    text: str = ""
    chunks: list[Chunk] = Field(default_factory=list)


class Citation(BaseModel):
    chunk_ids: list[str]
    atom_id: str | None = None
    relation: Relation = "quotation"


class Sample(BaseModel):
    sample_id: str
    question: str
    docs: list[Doc] = Field(default_factory=list)
    answer: str = ""
    gold_citations: list[Citation] = Field(default_factory=list)


class AtomicFact(BaseModel):
    atom_id: str
    text: str
    source_sentence_idx: int | None = None


class Prediction(BaseModel):
    sample_id: str
    predicted_citations: list[Citation] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# JSONL helpers
# ---------------------------------------------------------------------------

def load_jsonl(path: str | Path, model: type[BaseModel]) -> list[BaseModel]:
    """Load a JSONL file into a list of pydantic models."""
    out: list[BaseModel] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(model.model_validate_json(line))
    return out


def dump_jsonl(records: Iterable[BaseModel | dict[str, Any]], path: str | Path) -> int:
    """Dump pydantic models (or dicts) to JSONL. Returns number of records written."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with p.open("w", encoding="utf-8") as f:
        for r in records:
            if isinstance(r, BaseModel):
                f.write(r.model_dump_json())
            else:
                f.write(json.dumps(r, ensure_ascii=False))
            f.write("\n")
            n += 1
    return n
