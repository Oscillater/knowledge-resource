from src.data.schema import Chunk, Doc
from src.retrieval.mock_retriever import MockRetriever


def _docs():
    return [
        Doc(
            doc_id="d1",
            chunks=[
                Chunk(chunk_id="d1-c0", doc_id="d1", text="原子事实分解 三色高亮 溯源"),
                Chunk(chunk_id="d1-c1", doc_id="d1", text="完全无关的内容随便写"),
            ],
        ),
        Doc(
            doc_id="d2",
            chunks=[Chunk(chunk_id="d2-c0", doc_id="d2", text="原子事实 NLI 信号融合")],
        ),
    ]


def test_mock_retriever_topk_orders_by_overlap():
    r = MockRetriever()
    r.index(_docs())
    out = r.retrieve("原子事实分解", k=2)
    assert len(out) == 2
    # The two relevant chunks (d1-c0, d2-c0) should rank above the irrelevant one
    assert "d1-c1" not in {c.chunk_id for c in out}


def test_mock_retriever_empty_index():
    r = MockRetriever()
    assert r.retrieve("anything", k=3) == []


def test_mock_retriever_k_clamps_to_corpus():
    r = MockRetriever()
    r.index(_docs())
    out = r.retrieve("原子事实", k=999)
    assert len(out) == 3
