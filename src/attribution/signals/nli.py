"""NLI signal — Mock (overlap + negation), real (DeBERTa-v3 MNLI), and LLM judge.

All return a scalar in [0, 1] interpreted as P(chunk entails atom).
"""

from __future__ import annotations

import os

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


class LLMJudgeNLI(SignalScorer):
    """GPT-4o-mini as NLI judge. Maps verdict → {entail:1.0, neutral:0.5, contradict:0.0}."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        env_key: str = "OPENAI_API_KEY",
    ):
        self.base_url = base_url or os.environ.get("YUNWU_BASE_URL")
        self.model = model or os.environ.get("JUDGE_MODEL") or "gpt-4o-mini"
        self.env_key = env_key

    def score(self, atom: str, chunk: str) -> float:
        from openai import OpenAI

        from src.telemetry.token_tracker import get_tracker

        api_key = os.environ.get("YUNWU_API_KEY") or os.environ.get(self.env_key)
        if not api_key:
            raise RuntimeError(
                f"Neither YUNWU_API_KEY nor {self.env_key} is set; LLMJudgeNLI requires an API key."
            )
        client = OpenAI(api_key=api_key, base_url=self.base_url)
        resp = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": JUDGE_PROMPT.format(chunk=chunk, atom=atom)}],
            temperature=0.0,
            max_tokens=4,
        )
        get_tracker().record_response(self.model, resp)
        verdict = (resp.choices[0].message.content or "").strip().lower()
        if "entail" in verdict:
            return 1.0
        if "contradict" in verdict:
            return 0.0
        return 0.5
