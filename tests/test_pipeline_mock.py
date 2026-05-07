import pytest

from src.attribution.pipeline import Pipeline
from src.data.schema import Chunk, Doc, Prediction, Sample


def _sample():
    return Sample(
        sample_id="s1",
        question="D&A 框架的核心组件是什么？",
        docs=[
            Doc(
                doc_id="d1",
                chunks=[
                    Chunk(chunk_id="d1-c0", doc_id="d1", text="D&A 框架包含原子事实分解 NLI Sim JSD"),
                    Chunk(chunk_id="d1-c1", doc_id="d1", text="无关的填充段落"),
                ],
            )
        ],
    )


def test_pipeline_mock_returns_prediction():
    p = Pipeline(compute_backend="mock")
    pred = p.run(_sample())
    assert isinstance(pred, Prediction)
    assert pred.sample_id == "s1"
    # Official LongBench-Cite format
    assert pred.prediction != ""
    assert "<statement>" in pred.prediction
    assert isinstance(pred.statements, list)
    assert len(pred.statements) >= 1


def test_pipeline_mock_passes_meta_into_prediction():
    s = _sample()
    s.meta = {"idx": 42, "dataset": "hotpotqa", "few_shot_scores": [{"foo": 1}]}
    pred = Pipeline(compute_backend="mock").run(s)
    assert pred.idx == 42
    assert pred.dataset == "hotpotqa"
    assert pred.few_shot_scores == [{"foo": 1}]


def test_pipeline_local_gpu_raises():
    with pytest.raises(NotImplementedError):
        Pipeline(compute_backend="local_gpu")


def test_pipeline_unknown_backend_raises():
    with pytest.raises(ValueError):
        Pipeline(compute_backend="foo")  # type: ignore[arg-type]
