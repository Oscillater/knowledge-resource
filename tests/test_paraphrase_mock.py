from src.data.paraphrase_mock import MockParaphraser, build_mock_testset


def test_synonym_changes_text():
    pp = MockParaphraser()
    out = pp.paraphrase("实验结果显著提升了准确率。", "synonym")
    assert "测试" in out and "明显" in out and "提高" in out


def test_compress_shrinks():
    pp = MockParaphraser()
    src = "这是非常重要的实验。它显著提升了准确率。最终我们得到了完全令人满意的结果。"
    out = pp.paraphrase(src, "compress")
    assert len(out) < len(src)


def test_inference_has_connective():
    pp = MockParaphraser()
    out = pp.paraphrase("BM25 是检索方法。它对改写不鲁棒。", "inference")
    assert any(c in out for c in ["因此", "这意味着", "由此可知", "从而", "所以"])


def test_build_mock_testset_size_and_schema(tmp_path):
    out = tmp_path / "para.jsonl"
    samples = build_mock_testset(n_per_kind=70, out_path=out)
    assert len(samples) == 210
    kinds = {s.gold_citations[0].relation for s in samples}
    assert kinds == {"quotation", "compression", "inference"}
    # every sample has 1 doc, 1 chunk, 1 gold_citation
    for s in samples:
        assert len(s.docs) == 1
        assert len(s.docs[0].chunks) == 1
        assert s.answer
    assert out.exists() and out.read_text(encoding="utf-8").count("\n") == 210
