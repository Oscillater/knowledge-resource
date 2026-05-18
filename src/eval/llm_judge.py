"""LLM-judge scorer for LongBench-Cite.

Mirrors the official `LongBench-Cite/auto_scorer.py` from THUDM/LongCite.
Three GPT-graded judgments:

  * `is_support`   — does the joined evidence support the statement?
                     [[Fully supported]]=1.0  [[Partially supported]]=0.5  [[No support]]=0.0
  * `is_relevant`  — does a single citation chunk contain key info of the statement?
                     [[Relevant]]=1.0  [[Unrelevant]]=0.0
  * `need_citation` — does an *uncited* statement actually need a citation?
                     Used by recall for statements without any chunk_ids.

Recall is the mean is_support over cited statements (plus `1 - need_citation`
for uncited ones). Precision is the mean is_relevant across all individual
(statement, chunk) pairs. F1 is harmonic mean.

We DO NOT rewrite the prompt templates — they are copied verbatim from
the official scorer to keep numbers comparable.

The judge LLM is dispatched through the same yunwu-friendly OpenAI client
used by `src.attribution.signals.nli.LLMJudgeNLI`. A `judge_fn` hook lets
tests inject deterministic responses without touching the network.
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from typing import Callable, Iterable

from src.data.schema import Prediction

# ---------------------------------------------------------------------------
# Prompt templates — copied verbatim from official auto_scorer.py
# ---------------------------------------------------------------------------

NEED_CITATION_TEMPLATE = """You are an expert in evaluating text quality. You will receive a user's question regarding their uploaded document (due to the length of the document, it is not shown to you), an AI assistant's response based on the document, and a sentence from the response. Your task is to determine whether this sentence is a factual statement made based on the information in the document that requires citation, rather than an introductory sentence, transition sentence, or a summary, reasoning, or inference based on the previous response.
Ensure that you do not use any other external information during your evaluation.
Please first provide your judgment (answer with [[Yes]] or [[No]]), then provide your analysis in the format "Need Citation: [[Yes/No]] Analysis: ...".\n\n{}
"""

SUPPORT_TEMPLATE = """You are an expert in evaluating text quality. You will receive a user's question about an uploaded document, a factual statement from an AI assistant's response based on that document, and a snippet from the document (since the document is too long to display in full). Your task is to carefully assess whether this statement is supported by the snippet. Please use the following scale to generate your rating:
- [[Fully supported]] - Most information in the statement is supported by or extracted from the snippet. This applies only to cases where the statement and parts of the snippet are almost identical.
- [[Partially supported]] - More than half of the content in the statement is supported by the snippet, but a small portion is either not mentioned or contradicts the snippet. For example, if the statement has two key points and the snippet supports only one of them, it should be considered [Partially supported].
- [[No support]] - The statement is largely unrelated to the snippet, or most key points in the statement do not align with the content of the snippet.
Ensure that you do not use any information or knowledge outside of the snippet when evaluating.
Please provide the rating first, followed by the analysis, in the format "Rating: [[...]] Analysis: ...". \n\n{}"""

RELEVANT_TEMPLATE = """You are an expert in evaluating text quality. You will receive a user's question about an uploaded document, a factual statement from an AI assistant's response based on that document, and a snippet from the document (since the document is too long to display in full). Your task is to carefully assess whether the snippet contains some key information of the statement. Please use the following grades to generate the rating:
- [[Relevant]] - Some key points of the statement are supported by the snippet or extracted from it.
- [[Unrelevant]] - The statement is almostly unrelated to the snippet, or all key points of the statement are inconsistent with the snippet content.
Ensure that you do not use any information or knowledge outside of the snippet when evaluating.
Please provide the rating first, followed by the analysis, in the format "Rating: [[...]] Analysis: ...". \n\n{}"""

_BRACKET_RE = re.compile(r"\[\[([ /a-zA-Z]+)\]\]")


def _need_citation_score(s: str) -> float | None:
    m = _BRACKET_RE.findall(s)
    if not m:
        return None
    return 1.0 if "yes" in m[0].lower() else 0.0


def _support_score(s: str) -> float | None:
    m = _BRACKET_RE.findall(s)
    if not m:
        return None
    v = m[0].lower()
    if "fully" in v:
        return 1.0
    if "partially" in v:
        return 0.5
    return 0.0


def _relevant_score(s: str) -> float | None:
    m = _BRACKET_RE.findall(s)
    if not m:
        return None
    return 0.0 if "unrelevant" in m[0].lower() else 1.0


def _cat_qa_and_statement(question: str, answer: str, statement: str) -> str:
    return (
        f"<question>\n{question.strip()}\n</question>\n\n"
        f"<response>\n{answer.strip()}\n</response>\n\n"
        f"<sentence>\n{statement.strip()}\n</sentence>"
    )


def _cat_q_s_ctx(question: str, statement: str, ctx: str) -> str:
    return (
        f"<question>\n{question.strip()}\n</question>\n\n"
        f"<statement>\n{statement.strip()}\n</statement>\n\n"
        f"<snippet>\n{ctx.strip()}\n</snippet>\n\n"
    )


# ---------------------------------------------------------------------------
# Default judge_fn — yunwu OpenAI-compatible client
# ---------------------------------------------------------------------------

JudgeFn = Callable[[str, str, int], str]
"""Signature: judge_fn(prompt, model, max_tokens) -> raw_text"""


def _default_judge_fn(prompt: str, model: str, max_tokens: int) -> str:
    from openai import OpenAI

    from src.telemetry.token_tracker import get_tracker

    api_key = os.environ.get("YUNWU_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Neither YUNWU_API_KEY nor OPENAI_API_KEY is set; "
            "score_longbench_cite requires an API key."
        )
    base_url = os.environ.get("YUNWU_BASE_URL")
    client = OpenAI(api_key=api_key, base_url=base_url)
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=max_tokens,
        stop=["Analysis:"],
    )
    get_tracker().record_response(model, resp)
    return resp.choices[0].message.content or ""


# ---------------------------------------------------------------------------
# Per-sample scoring
# ---------------------------------------------------------------------------


def _judge_with_retries(
    prompt: str,
    model: str,
    max_tokens: int,
    parser: Callable[[str], float | None],
    judge_fn: JudgeFn,
    max_retries: int = 3,
) -> float | None:
    for _ in range(max_retries):
        out = judge_fn(prompt, model, max_tokens)
        score = parser(out)
        if score is not None:
            return score
    return None


def score_longbench_cite(
    prediction: Prediction,
    *,
    judge_model: str | None = None,
    judge_fn: JudgeFn | None = None,
) -> dict:
    """Score one Prediction (self-contained — official LongBench-Cite format).

    Mirrors `auto_scorer.get_citation_score`: iterates over
    ``prediction.statements``; for each cited statement, joins
    ``citation[*].cite`` and calls is_support; for uncited statements, calls
    need_citation and uses ``1 - need_citation`` as recall. Precision is the
    mean is_relevant across all per-citation pairs.

    Args:
      prediction:  pipeline output (already postprocessed into statements).
      judge_model: model name (default: env JUDGE_MODEL or "gpt-4o-mini").
      judge_fn:    injectable for tests; default hits yunwu OpenAI endpoint.

    Returns:
      ``{citation_recall, citation_precision, citation_f1, n_statements,
         n_pairs, sample_id, dataset, idx}``
    """
    model = judge_model or os.environ.get("JUDGE_MODEL") or "gpt-4o-mini"
    fn = judge_fn or _default_judge_fn

    question = prediction.query
    # Mirrors auto_scorer.py:188-190: send the model's own response (with
    # <cite>/<statement> tags stripped) to the need_citation judge.
    # `Prediction.answer` is the dataset's gold reference and must NOT leak
    # into the prompt — that would tell the judge what the right answer looks
    # like and corrupt the verdict on uncited statements.
    raw_pred = prediction.prediction or ""
    raw_pred = re.sub(r"<cite>.*?</cite>", "", raw_pred, flags=re.DOTALL)
    answer = raw_pred.replace("<statement>", "").replace("</statement>", "")

    recall_scores: list[float] = []
    precision_scores: list[float] = []

    for st in prediction.statements:
        statement = st.statement
        if not statement:
            continue
        cite_texts = [c.cite for c in st.citation if c.cite]

        if cite_texts:
            ctx = "\n\n".join(cite_texts)
            prompt = SUPPORT_TEMPLATE.format(_cat_q_s_ctx(question, statement, ctx))
            s = _judge_with_retries(prompt, model, 10, _support_score, fn)
            if s is not None:
                recall_scores.append(s)
        else:
            prompt = NEED_CITATION_TEMPLATE.format(
                _cat_qa_and_statement(question, answer, statement)
            )
            s = _judge_with_retries(prompt, model, 10, _need_citation_score, fn)
            if s is not None:
                recall_scores.append(1.0 - s)

        for ct in cite_texts:
            prompt = RELEVANT_TEMPLATE.format(_cat_q_s_ctx(question, statement, ct))
            s = _judge_with_retries(prompt, model, 10, _relevant_score, fn)
            if s is not None:
                precision_scores.append(s)

    recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    precision = sum(precision_scores) / len(precision_scores) if precision_scores else 0.0
    f1 = (2 * recall * precision / (recall + precision)) if (recall + precision) else 0.0

    dataset = prediction.dataset or (
        prediction.sample_id.split("::", 1)[0] if "::" in prediction.sample_id else "unknown"
    )
    return {
        "sample_id": prediction.sample_id,
        "idx": prediction.idx,
        "dataset": dataset,
        "citation_recall": recall,
        "citation_precision": precision,
        "citation_f1": f1,
        "n_statements": len(recall_scores),
        "n_pairs": len(precision_scores),
    }


# ---------------------------------------------------------------------------
# Aggregation across samples
# ---------------------------------------------------------------------------

# `multifieldqa_en` and `multifieldqa_zh` are excluded from the headline avg
# because the official benchmark reports a merged `multifieldqa` score; see
# THUDM/LongCite/LongBench-Cite/eval_cite.py.
_AVG_EXCLUDE = {"multifieldqa_en", "multifieldqa_zh"}


def aggregate_by_dataset(per_sample: Iterable[dict]) -> dict:
    """Group per-sample results by dataset, compute headline averages."""
    by_ds: dict[str, list[dict]] = defaultdict(list)
    for r in per_sample:
        by_ds[r.get("dataset", "unknown")].append(r)

    scores: dict[str, dict[str, float]] = {}
    for ds, items in by_ds.items():
        n = len(items) or 1
        scores[ds] = {
            "n": float(len(items)),
            "citation_recall": sum(x["citation_recall"] for x in items) / n,
            "citation_precision": sum(x["citation_precision"] for x in items) / n,
            "citation_f1": sum(x["citation_f1"] for x in items) / n,
        }

    headline_keys = [k for k in scores if k not in _AVG_EXCLUDE]
    if headline_keys:
        avg_recall = sum(scores[k]["citation_recall"] for k in headline_keys) / len(headline_keys)
        avg_precision = sum(scores[k]["citation_precision"] for k in headline_keys) / len(headline_keys)
        avg_f1 = sum(scores[k]["citation_f1"] for k in headline_keys) / len(headline_keys)
    else:
        avg_recall = avg_precision = avg_f1 = 0.0

    return {
        "scores": scores,
        "avg_citation_recall": avg_recall,
        "avg_citation_precision": avg_precision,
        "avg_citation_f1": avg_f1,
        "n_total": sum(len(v) for v in by_ds.values()),
    }
