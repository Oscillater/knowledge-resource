from src.attribution.signals.nli import MockNLI
from src.attribution.signals.sim import MockSim


def test_sim_identical_high():
    s = MockSim().score("BM25 是检索方法", "BM25 是检索方法")
    assert s > 0.8


def test_sim_unrelated_low():
    s = MockSim().score("今天天气真好", "BM25 是检索方法")
    assert s < 0.2


def test_nli_paraphrase_positive():
    s = MockNLI().score("它依赖词频统计", "它依赖词频统计，对改写不鲁棒")
    assert s > 0.5


def test_nli_negation_penalised():
    pos = MockNLI().score("BM25 对改写鲁棒", "BM25 对改写鲁棒")
    neg = MockNLI().score("BM25 对改写不鲁棒", "BM25 对改写鲁棒")
    assert neg < pos


def test_score_batch_shape():
    out = MockSim().score_batch(["a", "b"], ["c", "d", "e"])
    assert out.shape == (2, 3)
