from src.attribution.decompose import MockDecomposer


def test_simple_split():
    d = MockDecomposer()
    atoms = d.decompose("BGE-small 是嵌入模型。它在 CPU 上能跑。")
    assert len(atoms) == 2
    assert atoms[0].atom_id == "a0"
    assert "嵌入模型" in atoms[0].text


def test_conjunction_split():
    d = MockDecomposer()
    atoms = d.decompose("它支持长上下文，并且推理速度很快。")
    # 「并且」应触发 intra-sentence split
    assert len(atoms) >= 2


def test_empty_returns_empty():
    assert MockDecomposer().decompose("") == []
    assert MockDecomposer().decompose("   ") == []


def test_filters_short():
    atoms = MockDecomposer().decompose("好。" * 20)
    assert atoms == []
