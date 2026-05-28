"""Sliding-window block grouping for sentence-level retrieval.

Groups N contiguous sentences into a "block" that's retrieved as a unit.

Motivated by LBC trajectory analysis: 50-60% of LAC-S cites cluster within
±5 sentences, and 53% of D&A failures are BGE sentence-level recall misses.
Block-level retrieval addresses both: gold sentence gets brought in via its
neighbours; boilerplate sentences cluster together and stop winning every
atom independently.
"""

from __future__ import annotations


def build_sliding_blocks(
    sents: list[dict],
    window: int = 5,
    overlap: int = 2,
) -> list[dict]:
    """Group ``sents`` into overlapping sliding-window blocks.

    Each ``sents`` row is from ``text_split_by_punctuation`` or the TROVE
    override path: ``{c_idx, content, start_idx, end_idx}``. Each output row
    is a block with the same keys plus ``block_member_cidxs`` listing the
    underlying sentence c_idxs (for downstream cite expansion).

    ``window`` is the number of sentences per block, ``overlap`` is how many
    sentences two adjacent blocks share. Step = max(1, window - overlap).
    """
    if not sents:
        return []
    if window < 1:
        raise ValueError("window must be >= 1")
    if overlap < 0 or overlap >= window:
        raise ValueError("overlap must be in [0, window)")

    step = max(1, window - overlap)
    blocks: list[dict] = []
    n = len(sents)
    for start in range(0, n, step):
        end = min(start + window, n)
        members = sents[start:end]
        if not members:
            break
        # Representative c_idx = first sentence's c_idx (stable, in-doc index).
        block_cidx = int(members[0]["c_idx"])
        content = " ".join(str(s["content"]) for s in members)
        blocks.append(
            {
                "c_idx": block_cidx,
                "content": content,
                "start_idx": int(members[0]["start_idx"]),
                "end_idx": int(members[-1]["end_idx"]),
                "block_member_cidxs": [int(s["c_idx"]) for s in members],
            }
        )
        # Stop when this window already touched the end of `sents`.
        if end >= n:
            break
    return blocks
