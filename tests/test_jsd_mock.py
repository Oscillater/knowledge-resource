import numpy as np

from src.attribution.signals.jsd import MockJSD


def test_jsd_in_unit_range():
    j = MockJSD()
    for atom, chunk in [("a", "b"), ("hello", "hello"), ("foo bar", "completely unrelated")]:
        s = j.score(atom, chunk)
        assert 0.0 <= s <= 1.0


def test_jsd_deterministic():
    j = MockJSD()
    a, c = "原子事实", "证据片段"
    assert j.score(a, c) == j.score(a, c)


def test_jsd_score_batch_shape():
    j = MockJSD()
    out = j.score_batch(["a1", "a2"], ["c1", "c2", "c3"])
    assert isinstance(out, np.ndarray)
    assert out.shape == (2, 3)
    assert ((out >= 0.0) & (out <= 1.0)).all()
