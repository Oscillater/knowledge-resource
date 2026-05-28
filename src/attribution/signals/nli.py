"""NLI signal — Mock (overlap + negation), real (DeBERTa-v3 MNLI), and LLM judge.

All return a scalar in [0, 1] interpreted as P(chunk entails atom).
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

from src.telemetry.token_tracker import get_tracker

from .base import SignalScorer
from .sim import _tokens

_NEGATION = {"不", "无", "非", "没", "未", "别", "莫", "勿"}


class MockNLI(SignalScorer):
    """Heuristic NLI: token overlap, penalised when negation polarity differs."""

    def score(self, atom: str, chunk: str) -> float:
        a, c = _tokens(atom), _tokens(chunk)
        if not a or not c:
            return 0.0
        overlap = len(a & c) / max(1, len(a))
        a_neg = any(n in atom for n in _NEGATION)
        c_neg = any(n in chunk for n in _NEGATION)
        # Penalise only when the hypothesis (atom) asserts a negation that
        # the premise (chunk) doesn't support — the reverse case (premise
        # contains extra negated detail) shouldn't kill entailment of the
        # affirmative atom.
        if a_neg and not c_neg:
            overlap *= 0.3
        return min(1.0, overlap)


class DebertaNLI(SignalScorer):
    """DeBERTa-v3-base MNLI/FEVER/ANLI on CPU. Returns entailment probability."""

    MODEL_NAME = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or self.MODEL_NAME
        self._tok = None
        self._model = None
        self._entail_idx: int | None = None

    def _load(self):
        if self._model is not None:
            return self._tok, self._model
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "DebertaNLI requires the `cpu-models` extra. Run:  uv sync --extra cpu-models"
            ) from e
        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.eval()
        # find entailment label index
        id2label = {int(k): v.lower() for k, v in self._model.config.id2label.items()}
        for idx, lab in id2label.items():
            if "entail" in lab:
                self._entail_idx = idx
                break
        if self._entail_idx is None:
            self._entail_idx = 0
        return self._tok, self._model

    def score(self, atom: str, chunk: str) -> float:
        import torch

        tok, mdl = self._load()
        # Premise = chunk, hypothesis = atom
        enc = tok(chunk, atom, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            logits = mdl(**enc).logits[0]
            probs = torch.softmax(logits, dim=-1)
        return float(probs[self._entail_idx].item())


JUDGE_PROMPT = (
    "Premise: {chunk}\nHypothesis: {atom}\n"
    "Does the premise entail the hypothesis? Answer one word: entail, contradict, or neutral."
)


def _continuous_entail_from_logprobs(resp) -> float | None:
    """Extract P(entail) from the first generated token's top_logprobs.

    Returns ``softmax([logP(entail), logP(neutral), logP(contradict)])[0]``,
    matching tokens by case-insensitive prefix. Falls back to ``None`` if the
    response doesn't carry logprobs or if none of the three verdict tokens
    appear in the top_logprobs slate.
    """
    import math

    try:
        first = resp.choices[0].logprobs.content[0]
    except (AttributeError, IndexError, TypeError):
        return None
    if not getattr(first, "top_logprobs", None):
        return None

    # Match prefix (gpt-4o-mini may emit "entail" / "neutral" / "contradict",
    # or with leading space, possibly truncated to "ent" / "neu" / "con").
    cls_logps: dict[str, float] = {}
    for tok in first.top_logprobs:
        # Each tok is a TopLogprob with .token (str) and .logprob (float)
        t = (tok.token or "").strip().lower()
        if not t:
            continue
        for cls in ("entail", "neutral", "contradict"):
            if cls.startswith(t) or t.startswith(cls[:3]):
                # Keep the highest logprob if a class appears multiple times.
                cls_logps[cls] = max(cls_logps.get(cls, -1e30), float(tok.logprob))
                break

    if "entail" not in cls_logps:
        # If "entail" isn't in the top slate at all, P(entail) is very small
        # but we can't compute precise softmax. Return None → fallback to
        # verdict mapping (which would give 0.5 for neutral, 0.0 for contradict).
        return None

    # If neutral/contradict missing, assume very low (-30) so they barely
    # contribute to the denominator.
    logps = [cls_logps.get(cls, -30.0) for cls in ("entail", "neutral", "contradict")]
    m = max(logps)
    exps = [math.exp(lp - m) for lp in logps]
    z = sum(exps)
    return float(exps[0] / z)


class LLMJudgeNLI(SignalScorer):
    """GPT-4o-mini as NLI judge. Maps verdict → {entail:1.0, neutral:0.5, contradict:0.0}."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        env_key: str = "OPENAI_API_KEY",
        max_workers: int = 16,
        use_logprobs: bool = True,
        logprob_floor: float = 0.5,
    ):
        self.base_url = base_url or os.environ.get("YUNWU_BASE_URL")
        # NLI is called inside the D&A pipeline (potentially 1000s of calls per
        # eval batch); evaluator's JUDGE_MODEL may be a strict/expensive model
        # like gpt-4o-2024-05-13. Keep the two decoupled via NLI_MODEL.
        self.model = (
            model
            or os.environ.get("NLI_MODEL")
            or os.environ.get("JUDGE_MODEL")
            or "gpt-4o-mini"
        )
        self.env_key = env_key
        self.max_workers = max_workers
        # When True, ask API for top_logprobs and compute continuous P(entail)
        # via softmax over the first generated token's entail/neutral/contradict
        # probabilities. Defeats the 78% saturation at 0.5 on 3-bucket verdict
        # mapping (see TROVE/WiCE/paraphrase v2 trajectory analysis). Falls back
        # to verdict-string mapping when logprobs unavailable.
        self.use_logprobs = use_logprobs
        # Floor on continuous P(entail). When the LLM is "confidently neutral"
        # P(entail) can drop to 0.018, which is informative locally but breaks
        # fusion calibration — TROVE gold cands are over-represented in the
        # confident-neutral bucket (anti-calibration). Flooring at 0.5 preserves
        # the strong-entail upside (P>0.5 still flows through) while preventing
        # downward demotion of ambiguous-but-real-entail pairs.
        self.logprob_floor = logprob_floor
        self._client = None

    def _get_client(self):
        from openai import OpenAI

        if self._client is None:
            api_key = os.environ.get("YUNWU_API_KEY") or os.environ.get(self.env_key)
            if not api_key:
                raise RuntimeError(
                    f"Neither YUNWU_API_KEY nor {self.env_key} is set; LLMJudgeNLI requires an API key."
                )
            self._client = OpenAI(api_key=api_key, base_url=self.base_url)
        return self._client

    def _score_one(self, client, atom: str, chunk: str) -> float:
        kwargs = dict(
            model=self.model,
            messages=[{"role": "user", "content": JUDGE_PROMPT.format(chunk=chunk, atom=atom)}],
            temperature=0.0,
            max_tokens=4,
        )
        if self.use_logprobs:
            kwargs["logprobs"] = True
            kwargs["top_logprobs"] = 5
        resp = client.chat.completions.create(**kwargs)
        get_tracker().record_response(self.model, resp)

        if self.use_logprobs:
            cont = _continuous_entail_from_logprobs(resp)
            if cont is not None:
                # Apply asymmetric floor: model's "confident neutral / contradict"
                # is anti-calibrated on attribution datasets (gold over-represented
                # in low-P(entail) bucket). Floor at 0.5 keeps the upside.
                return max(self.logprob_floor, cont)
            # Fallback to verdict mapping if logprobs missing/unparseable

        verdict = (resp.choices[0].message.content or "").strip().lower()
        if "entail" in verdict:
            return 1.0
        if "contradict" in verdict:
            return 0.0
        return 0.5

    def score(self, atom: str, chunk: str) -> float:
        return self._score_one(self._get_client(), atom, chunk)

    def score_many(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Concurrent NLI for a batch. Preserves input order. Falls back to
        serial when batch is trivial or workers are disabled."""
        if not pairs:
            return []
        if len(pairs) == 1 or self.max_workers <= 1:
            return [self.score(a, c) for a, c in pairs]
        client = self._get_client()
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            futs = [ex.submit(self._score_one, client, a, c) for a, c in pairs]
            return [f.result() for f in futs]
