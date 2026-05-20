"""Shared sentence-chunk lookup for offline scripts (`dump_jsd.py`,
`refuse_with_jsd.py`).

Mirrors the dataset-dispatch logic baked into `Pipeline.run()`:

- TROVE samples: each input chunk is already one sentence; bypass punctuation
  splitting and use ``sample.docs[*].chunks`` directly. Chunk ids look like
  ``trove::<doc>-<sent>``.
- Other datasets (paraphrase v2 / LBC fallbacks): concatenate the first doc's
  text and run ``text_split_by_punctuation``. Chunk ids look like ``sent::N``.

Both branches return the same ``(c_idx, text, chunk_id, start_char, end_char)``
shape so callers can stay agnostic.
"""

from __future__ import annotations

from typing import Any

from src.utils.text_split import text_split_by_punctuation


def sentence_lookup(sample: Any) -> list[dict]:
    """Return per-sentence lookup rows for ``sample``.

    Each row: ``{"c_idx": int, "content": str, "chunk_id": str,
    "start_idx": int, "end_idx": int}``.

    ``sample`` may be a pydantic ``Sample`` or a plain dict (decoded JSON);
    both are supported so callers using ``json.load`` and callers using
    ``load_jsonl(..., Sample)`` work the same way.
    """
    meta = _attr(sample, "meta", {}) or {}
    dataset = str(meta.get("dataset", ""))
    docs = _attr(sample, "docs", []) or []

    if dataset == "trove" and docs:
        rows: list[dict] = []
        cursor = 0
        for doc in docs:
            chunks = _attr(doc, "chunks", []) or []
            for ch in chunks:
                text = _attr(ch, "text", "") or ""
                rows.append(
                    {
                        "c_idx": len(rows),
                        "content": text,
                        "chunk_id": _attr(ch, "chunk_id", ""),
                        "start_idx": cursor,
                        "end_idx": cursor + len(text),
                    }
                )
                cursor += len(text)
        return rows

    # Legacy path: single-doc concatenation + punctuation split.
    if not docs:
        return []
    first = docs[0]
    full = _attr(first, "text", "") or ""
    sents = text_split_by_punctuation(full, return_dict=True)
    return [
        {
            "c_idx": int(s["c_idx"]),
            "content": s["content"],
            "chunk_id": f"sent::{int(s['c_idx'])}",
            "start_idx": int(s["start_idx"]),
            "end_idx": int(s["end_idx"]) if s.get("end_idx") is not None else int(s["start_idx"]) + len(s["content"]),
        }
        for s in sents
    ]


def _attr(obj: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from either a pydantic model or a plain dict."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)
