"""Tests for block_dna mode + sliding-window block grouping."""

from __future__ import annotations

import pytest

from src.utils.block_split import build_sliding_blocks


def _sent(c_idx: int, text: str = None):
    text = text or f"sentence-{c_idx}."
    return {
        "c_idx": c_idx,
        "content": text,
        "start_idx": c_idx * 20,
        "end_idx": (c_idx + 1) * 20,
    }


def test_build_sliding_blocks_basic_step():
    """window=5, overlap=2 → step=3 → blocks start at 0, 3, 6; block 6 covers
    [6..9] then we break (end >= n). 3 blocks total."""
    sents = [_sent(i) for i in range(10)]
    blocks = build_sliding_blocks(sents, window=5, overlap=2)
    assert len(blocks) == 3
    assert blocks[0]["block_member_cidxs"] == [0, 1, 2, 3, 4]
    assert blocks[1]["block_member_cidxs"] == [3, 4, 5, 6, 7]
    assert blocks[2]["block_member_cidxs"] == [6, 7, 8, 9]  # truncated


def test_block_content_joined():
    sents = [_sent(0, "A"), _sent(1, "B"), _sent(2, "C")]
    blocks = build_sliding_blocks(sents, window=2, overlap=0)
    assert blocks[0]["content"] == "A B"
    assert blocks[1]["content"] == "C"
    assert blocks[0]["c_idx"] == 0  # representative = first member
    assert blocks[1]["c_idx"] == 2


def test_block_span_covers_first_to_last_sent():
    sents = [_sent(i) for i in range(5)]
    blocks = build_sliding_blocks(sents, window=3, overlap=0)
    # window=3, overlap=0 → step=3 → blocks at [0,3], 2 blocks total.
    assert len(blocks) == 2
    # Block 0: sents 0..2; spans [0*20, 3*20] = [0, 60]
    assert blocks[0]["start_idx"] == 0
    assert blocks[0]["end_idx"] == 60
    # Block 1: sents 3..4; spans [3*20, 5*20] = [60, 100]
    assert blocks[1]["start_idx"] == 60
    assert blocks[1]["end_idx"] == 100


def test_empty_input():
    assert build_sliding_blocks([]) == []


def test_single_sentence():
    blocks = build_sliding_blocks([_sent(0, "lone")], window=5, overlap=2)
    assert len(blocks) == 1
    assert blocks[0]["block_member_cidxs"] == [0]
    assert blocks[0]["content"] == "lone"


def test_invalid_overlap_raises():
    sents = [_sent(0)]
    with pytest.raises(ValueError):
        build_sliding_blocks(sents, window=5, overlap=5)
    with pytest.raises(ValueError):
        build_sliding_blocks(sents, window=5, overlap=-1)


def test_pipeline_mock_block_dna_smoke():
    """Mock backend + block_dna mode on a tiny Sample produces non-empty
    predicted_citations with expanded chunk_ids (list of underlying sentences)."""
    from src.attribution.pipeline import Pipeline
    from src.data.schema import Chunk, Doc, Sample

    # Build a small sample with 12 sentence-level chunks
    text = ". ".join(f"sentence number {i}" for i in range(12)) + "."
    docs = [Doc(doc_id="d0", text=text, chunks=[])]
    sample = Sample(
        sample_id="s1",
        question="Q?",
        answer="sentence number 3 and sentence number 7 matter.",
        docs=docs,
        meta={"dataset": "test", "difficulty": "test"},
    )
    pipe = Pipeline(
        compute_backend="mock",
        mode="block_dna",
        block_window=4,
        block_overlap=1,
        max_cites_per_statement=2,
        decision_threshold=0.0,
    )
    pred = pipe.run(sample)
    # Should have some predicted citations (mock NLI returns ~0.5 → fusion passes
    # threshold 0.0 → top-2 cap)
    assert pred.sample_id == "s1"
    # chunk_ids must be lists (block expansion), each containing 1+ sent::N
    for cite in pred.predicted_citations:
        assert isinstance(cite.chunk_ids, list)
        assert len(cite.chunk_ids) >= 1
        for cid in cite.chunk_ids:
            assert cid.startswith("sent::")
