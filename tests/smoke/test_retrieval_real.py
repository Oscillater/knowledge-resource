"""CPU smoke tests for real retrieval models (BGE + Reranker).

Skipped by default; run with:  uv run pytest -m slow
"""

import pytest

from src.data.schema import Chunk, Doc

pytestmark = pytest.mark.slow


def _docs():
    return [
        Doc(
            doc_id="d1",
            chunks=[
                Chunk(chunk_id="d1-c0", doc_id="d1", text="原子事实分解可以提升细粒度溯源精度。"),
                Chunk(chunk_id="d1-c1", doc_id="d1", text="天气预报今天下雨。"),
            ],
        )
    ]


def test_bge_retriever_smoke():
    from src.retrieval.bge import BGERetriever

    r = BGERetriever()
    r.index(_docs())
    out = r.retrieve("原子事实分解", k=1)
    assert len(out) == 1
    assert out[0].chunk_id == "d1-c0"


def test_bge_reranker_smoke():
    from src.retrieval.reranker import BGEReranker

    chunks = _docs()[0].chunks
    out = BGEReranker().rerank("原子事实分解", chunks, top_n=1)
    assert out[0].chunk_id == "d1-c0"
