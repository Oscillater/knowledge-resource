"""Tests for src.eval.minicheck_judge — uses an injected fake scorer (no model load)."""

from __future__ import annotations

from src.data.schema import CitationSpan, Prediction, Statement
from src.eval.minicheck_judge import (
    MiniCheckScorer,
    _grade_support,
    score_longbench_cite,
)


class _FakeScorer(MiniCheckScorer):
    """Stub that returns canned probabilities in input order without loading the model."""

    def __init__(self, queue: list[float]):
        # Skip parent __init__ — we never touch the model.
        self._queue = list(queue)
        self.calls: list[tuple[str, str]] = []

    def predict_batch(self, pairs):
        self.calls.extend(pairs)
        out = []
        for _ in pairs:
            out.append(self._queue.pop(0) if self._queue else 0.0)
        return out


def _mk_pred(statements: list[Statement], dataset: str = "hotpotqa") -> Prediction:
    return Prediction(
        idx=0,
        dataset=dataset,
        query="Q?",
        answer="A.",
        prediction="raw",
        statements=statements,
        sample_id=f"{dataset}::0",
    )


def test_grade_support_thresholds():
    # default thresholds (0.85, 0.5)
    assert _grade_support(0.95, (0.85, 0.5)) == 1.0
    assert _grade_support(0.6, (0.85, 0.5)) == 0.5
    assert _grade_support(0.3, (0.85, 0.5)) == 0.0
    # boundary cases
    assert _grade_support(0.85, (0.85, 0.5)) == 1.0
    assert _grade_support(0.5, (0.85, 0.5)) == 0.5


def test_all_supported_and_relevant():
    pred = _mk_pred([
        Statement(
            statement="alpha and beta are present",
            citation=[
                CitationSpan(st_sent=0, ed_sent=0, start_char=0, end_char=5, cite="alpha"),
                CitationSpan(st_sent=1, ed_sent=1, start_char=6, end_char=10, cite="beta"),
            ],
        )
    ])
    # 1 support pair (joined cite) + 2 relevant pairs (per-citation)
    fake = _FakeScorer([0.95, 0.9, 0.92])  # all >= 0.85 and >= 0.5
    out = score_longbench_cite(pred, scorer=fake)
    assert out["citation_recall"] == 1.0
    assert out["citation_precision"] == 1.0
    assert out["citation_f1"] == 1.0
    assert out["dataset"] == "hotpotqa"
    assert out["judge_backend"] == "minicheck"


def test_partial_support_and_one_irrelevant():
    pred = _mk_pred([
        Statement(
            statement="stmt",
            citation=[
                CitationSpan(st_sent=0, ed_sent=0, start_char=0, end_char=5, cite="alpha"),
                CitationSpan(st_sent=1, ed_sent=1, start_char=6, end_char=10, cite="beta"),
            ],
        )
    ])
    # support=0.6 → partial (0.5); relevant probs: 0.7 (rel), 0.3 (unrel)
    fake = _FakeScorer([0.6, 0.7, 0.3])
    out = score_longbench_cite(pred, scorer=fake)
    assert out["citation_recall"] == 0.5
    assert out["citation_precision"] == 0.5  # 1/2 relevant
    assert abs(out["citation_f1"] - 0.5) < 1e-9


def test_uncited_strict_default():
    pred = _mk_pred([
        Statement(statement="cited", citation=[
            CitationSpan(st_sent=0, ed_sent=0, start_char=0, end_char=5, cite="alpha")
        ]),
        Statement(statement="uncited", citation=[]),  # no cite → strict = 0
    ])
    fake = _FakeScorer([0.9, 0.9])  # 1 support, 1 relevant
    out = score_longbench_cite(pred, scorer=fake)
    # recall = mean(1.0 [supported cited], 0.0 [uncited strict]) = 0.5
    assert out["citation_recall"] == 0.5
    assert out["citation_precision"] == 1.0
    assert out["n_statements"] == 2


def test_uncited_lenient():
    pred = _mk_pred([
        Statement(statement="cited", citation=[
            CitationSpan(st_sent=0, ed_sent=0, start_char=0, end_char=5, cite="alpha")
        ]),
        Statement(statement="uncited", citation=[]),
    ])
    fake = _FakeScorer([0.9, 0.9])
    out = score_longbench_cite(pred, scorer=fake, uncited_strategy="lenient")
    # recall = mean(1.0, 1.0) = 1.0
    assert out["citation_recall"] == 1.0


def test_uncited_skip():
    pred = _mk_pred([
        Statement(statement="cited", citation=[
            CitationSpan(st_sent=0, ed_sent=0, start_char=0, end_char=5, cite="alpha")
        ]),
        Statement(statement="uncited", citation=[]),
    ])
    fake = _FakeScorer([0.9, 0.9])
    out = score_longbench_cite(pred, scorer=fake, uncited_strategy="skip")
    # uncited dropped from denominator; recall = 1.0
    assert out["citation_recall"] == 1.0
    assert out["n_statements"] == 1


def test_empty_statements():
    pred = _mk_pred([])
    fake = _FakeScorer([])
    out = score_longbench_cite(pred, scorer=fake)
    assert out["citation_recall"] == 0.0
    assert out["citation_precision"] == 0.0
    assert out["citation_f1"] == 0.0


def test_dataset_inferred_from_sample_id():
    pred = Prediction(
        idx=0, query="Q?", prediction="raw",
        statements=[], sample_id="multifieldqa_en::3",
    )
    fake = _FakeScorer([])
    out = score_longbench_cite(pred, scorer=fake)
    assert out["dataset"] == "multifieldqa_en"
