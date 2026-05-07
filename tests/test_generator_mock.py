from src.data.schema import Chunk
from src.generation.mock_generator import MockGenerator


def test_mock_generator_emits_official_format():
    chunks = [
        Chunk(chunk_id="c1", doc_id="d1", text="alpha 论文提出了 D&A 框架"),
        Chunk(chunk_id="c2", doc_id="d1", text="beta 信号融合是关键"),
    ]
    out = MockGenerator().generate("D&A 是什么？", chunks)
    # Official LongBench-Cite raw format
    assert "<statement>" in out and "</statement>" in out
    assert "<cite>[0-0]</cite>" in out
    assert "<cite>[1-1]</cite>" in out


def test_mock_generator_no_chunks():
    out = MockGenerator().generate("Q", [])
    assert "未检索到" in out
    assert "<statement>" in out
