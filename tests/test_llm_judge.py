"""Tests for src.eval.llm_judge — uses an injected fake judge_fn (no API)."""

from __future__ import annotations

from src.data.schema import CitationSpan, Prediction, Statement
from src.eval.llm_judge import aggregate_by_dataset, score_longbench_cite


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


def _make_fake(verdicts: dict[str, str]):
    calls: list[tuple[str, str]] = []

    def fake(prompt: str, model: str, max_tokens: int) -> str:
        if "Fully supported" in prompt:
            kind = "support"
        elif "[[Relevant]]" in prompt:
            kind = "relevant"
        else:
            kind = "need_citation"
        calls.append((kind, model))
        return verdicts[kind]

    return fake, calls


def test_score_all_supported_and_relevant():
    pred = _mk_pred([
        Statement(
            statement="alpha and beta are present",
            citation=[
                CitationSpan(st_sent=0, ed_sent=0, start_char=0, end_char=5, cite="alpha"),
                CitationSpan(st_sent=1, ed_sent=1, start_char=6, end_char=10, cite="beta"),
            ],
        )
    ])
    fake, calls = _make_fake(
        {"support": "[[Fully supported]]", "relevant": "[[Relevant]]", "need_citation": "[[No]]"}
    )
    out = score_longbench_cite(pred, judge_fn=fake)

    assert out["citation_recall"] == 1.0
    assert out["citation_precision"] == 1.0
    assert out["citation_f1"] == 1.0
    assert out["dataset"] == "hotpotqa"
    kinds = [c[0] for c in calls]
    assert kinds.count("support") == 1
    assert kinds.count("relevant") == 2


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

    seq = iter([
        "[[Partially supported]]",
        "[[Relevant]]",
        "[[Unrelevant]]",
    ])

    def fake(prompt, model, max_tokens):
        return next(seq)

    out = score_longbench_cite(pred, judge_fn=fake)
    assert out["citation_recall"] == 0.5
    assert out["citation_precision"] == 0.5
    assert out["citation_f1"] == 0.5


def test_uncited_statement_uses_need_citation_inverse():
    pred = _mk_pred([Statement(statement="transition sentence", citation=[])])
    fake, calls = _make_fake(
        {"need_citation": "[[No]]", "support": "x", "relevant": "x"}
    )
    out = score_longbench_cite(pred, judge_fn=fake)
    assert out["citation_recall"] == 1.0
    assert out["n_pairs"] == 0
    assert out["citation_precision"] == 0.0
    assert calls[0][0] == "need_citation"


def test_aggregate_excludes_multifieldqa_lang_splits():
    per_sample = [
        {"dataset": "hotpotqa", "citation_recall": 1.0, "citation_precision": 1.0, "citation_f1": 1.0},
        {"dataset": "hotpotqa", "citation_recall": 0.5, "citation_precision": 0.5, "citation_f1": 0.5},
        {"dataset": "multifieldqa_en", "citation_recall": 0.0, "citation_precision": 0.0, "citation_f1": 0.0},
        {"dataset": "multifieldqa_zh", "citation_recall": 0.0, "citation_precision": 0.0, "citation_f1": 0.0},
        {"dataset": "dureader", "citation_recall": 0.5, "citation_precision": 0.5, "citation_f1": 0.5},
    ]
    agg = aggregate_by_dataset(per_sample)
    assert agg["scores"]["hotpotqa"]["citation_f1"] == 0.75
    assert abs(agg["avg_citation_f1"] - (0.75 + 0.5) / 2) < 1e-9
    assert agg["n_total"] == 5
