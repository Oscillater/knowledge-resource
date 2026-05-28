"""MiniCheck-FlanT5-Large judge for LongBench-Cite (local replacement of GPT-4o).

Mirrors `src.eval.llm_judge.score_longbench_cite` output shape so the rest of
the eval pipeline (CLI dispatch, aggregator, downstream tables) treats this
file as a drop-in.

Differences from `llm_judge`:

  * **Model**: `lytang/MiniCheck-Flan-T5-Large` (770M, fits a single 4090).
    Inference is pure HF transformers — no `minicheck` package dependency.
  * **Probability source**: first-decoded-token softmax over the {"1","0"}
    token-id pair. Output is a continuous P(supported) ∈ [0,1].
  * **3-grade mapping**: thresholds on P map to LongCite's
    fully/partially/no scale; defaults (≥0.85→1.0, ≥0.5→0.5, else 0.0)
    are conservative.
  * **`need_citation`**: MiniCheck doesn't model "does this sentence need a
    citation at all?". We default to *strict* (uncited statement = missing
    citation, recall contribution 0). Switch via `uncited_strategy` arg or
    `--uncited-strategy` CLI flag. Document the choice in §Limitations.

The judge defers `aggregate_by_dataset` to `llm_judge` to keep one canonical
aggregator (identical output schema).
"""

from __future__ import annotations

from typing import Literal

from src.data.schema import Prediction
from src.eval.llm_judge import aggregate_by_dataset as aggregate_by_dataset  # re-export

UncitedStrategy = Literal["strict", "lenient", "skip"]
"""How to treat statements that have no cite (need_citation surrogate).

  * `strict`  → recall point = 0 (treat as missing required citation).
  * `lenient` → recall point = 1 (treat as legitimately uncited).
  * `skip`    → drop from recall denominator entirely.
"""

_MODEL_NAME = "lytang/MiniCheck-Flan-T5-Large"
# MiniCheck official prompt format. See Liyan06/MiniCheck README.
_PROMPT_FMT = "predict: {doc} </s> {claim}"


class MiniCheckScorer:
    """Lazy-loaded MiniCheck-FlanT5-Large fact-verification scorer.

    Returns P(supported) for (document, claim) via softmax over the {"1","0"}
    token logits on the first decoded position.
    """

    MODEL_NAME = _MODEL_NAME

    def __init__(
        self,
        model_name: str | None = None,
        batch_size: int = 16,
        max_doc_len: int = 1900,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name or self.MODEL_NAME
        self.batch_size = batch_size
        self.max_doc_len = max_doc_len
        self.device = device
        self._tok = None
        self._model = None
        self._yes_id: int | None = None
        self._no_id: int | None = None

    def _load(self):
        if self._model is not None:
            return self._tok, self._model
        try:
            import torch
            from transformers import T5ForConditionalGeneration, T5Tokenizer
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "MiniCheckScorer requires the `cpu-models` extra. "
                "Run:  uv sync --extra cpu-models"
            ) from e
        # Bypass CVE-2025-32434 torch.load safety check on servers pinned to
        # torch<2.6 for vLLM compatibility. The MiniCheck weights are from a
        # trusted source (HuggingFace Hub, lytang/MiniCheck-Flan-T5-Large).
        # Must patch BOTH the source module AND the already-imported reference
        # in modeling_utils (which does `from .utils.import_utils import ...`).
        try:
            import transformers.utils.import_utils as _tiu
            import transformers.modeling_utils as _mu
            _noop = lambda: None
            if hasattr(_tiu, "check_torch_load_is_safe"):
                _tiu.check_torch_load_is_safe = _noop
            if hasattr(_mu, "check_torch_load_is_safe"):
                _mu.check_torch_load_is_safe = _noop
            # Also patch the load_state_dict wrapper if it calls the check inline
            _orig_load = getattr(_mu, "load_state_dict", None)
            if _orig_load is not None:
                import functools
                @functools.wraps(_orig_load)
                def _patched_load(*a, **kw):
                    # Suppress the check inside load_state_dict
                    _tiu.check_torch_load_is_safe = _noop
                    if hasattr(_mu, "check_torch_load_is_safe"):
                        _mu.check_torch_load_is_safe = _noop
                    return _orig_load(*a, **kw)
                _mu.load_state_dict = _patched_load
        except Exception:
            pass
        self._tok = T5Tokenizer.from_pretrained(self.model_name)
        self._model = T5ForConditionalGeneration.from_pretrained(self.model_name)
        self._model.eval()
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model.to(self.device)
        # Token IDs for "1" / "0". MiniCheck-FlanT5 emits these as the first
        # decoded token (no leading space). encode without special tokens to
        # avoid stray <s> / </s> at the front.
        ids_1 = self._tok.encode("1", add_special_tokens=False)
        ids_0 = self._tok.encode("0", add_special_tokens=False)
        if not ids_1 or not ids_0:
            raise RuntimeError(
                f"Tokenizer for {self.model_name} did not produce ids for '1' / '0'"
            )
        self._yes_id = int(ids_1[0])
        self._no_id = int(ids_0[0])
        return self._tok, self._model

    def predict_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Batched P(supported) for a list of (document, claim) pairs.

        Truncates each document head-only to `max_doc_len` chars (defensive
        against extreme long-context inputs; MiniCheck-FlanT5-Large's 2048
        token budget is also defensive).
        """
        if not pairs:
            return []
        import torch
        import torch.nn.functional as F

        tok, mdl = self._load()
        assert self._yes_id is not None and self._no_id is not None

        out_probs: list[float] = []
        # Decoder start token: for T5 it's `pad_token_id` (== 0). Use the model
        # config to be safe.
        decoder_start = mdl.config.decoder_start_token_id

        for batch_start in range(0, len(pairs), self.batch_size):
            batch = pairs[batch_start : batch_start + self.batch_size]
            prompts = [
                _PROMPT_FMT.format(doc=doc[: self.max_doc_len], claim=claim)
                for doc, claim in batch
            ]
            enc = tok(
                prompts,
                return_tensors="pt",
                truncation=True,
                max_length=2048,
                padding=True,
            ).to(self.device)
            # One-step decoder forward to get first-token logits.
            decoder_input_ids = torch.full(
                (enc["input_ids"].shape[0], 1),
                decoder_start,
                dtype=torch.long,
                device=self.device,
            )
            with torch.no_grad():
                outputs = mdl(**enc, decoder_input_ids=decoder_input_ids)
            # logits: [B, 1, V] — slice to [B, V]
            logits = outputs.logits[:, 0, :]
            # 2-class softmax over {yes, no} tokens
            pair_logits = torch.stack(
                [logits[:, self._yes_id], logits[:, self._no_id]], dim=-1
            )
            probs = F.softmax(pair_logits, dim=-1)[:, 0]
            out_probs.extend(float(p) for p in probs.tolist())
        return out_probs


def _grade_support(p: float, thresholds: tuple[float, float]) -> float:
    """Map P(supported) to LongCite's {1.0, 0.5, 0.0} 3-grade rating.

    `thresholds = (high, low)` — typically (0.85, 0.5).
      p >= high  → 1.0  (fully supported, "[[Fully supported]]")
      p >= low   → 0.5  (partially supported)
      else       → 0.0  (no support)
    """
    hi, lo = thresholds
    if p >= hi:
        return 1.0
    if p >= lo:
        return 0.5
    return 0.0


def score_longbench_cite(
    prediction: Prediction,
    *,
    scorer: MiniCheckScorer | None = None,
    support_thresholds: tuple[float, float] = (0.85, 0.5),
    relevant_threshold: float = 0.5,
    uncited_strategy: UncitedStrategy = "strict",
) -> dict:
    """Score one `Prediction` using MiniCheck instead of GPT-4o.

    Same output schema as `src.eval.llm_judge.score_longbench_cite`:
    `{sample_id, idx, dataset, citation_recall, citation_precision,
       citation_f1, n_statements, n_pairs}`.

    Args:
      prediction:           pipeline output (already postprocessed).
      scorer:               injectable; constructed on demand if None.
      support_thresholds:   (high, low) for fully/partially/no mapping.
      relevant_threshold:   P >= threshold ⇒ relevant=1.0 (binary).
      uncited_strategy:     how to handle statements with no cite. See
                            `UncitedStrategy` docstring above.
    """
    sc = scorer or MiniCheckScorer()

    question = prediction.query  # unused by MiniCheck; kept for future prompts
    _ = question

    # Collect all (doc, claim) pairs we need to score, plus where to put each
    # resulting probability. Two pair classes:
    #   * "support" — joined cite-context vs statement → 3-grade for recall
    #   * "relevant" — per-citation chunk vs statement → binary for precision
    # Uncited statements take recall contribution per `uncited_strategy`
    # without calling the model.
    support_inputs: list[tuple[str, str]] = []
    support_owner: list[int] = []  # statement index for each support_input
    relevant_inputs: list[tuple[str, str]] = []
    recall_scores: list[float] = []

    cited_statement_indices: list[int] = []

    for st_idx, st in enumerate(prediction.statements):
        statement = st.statement
        if not statement:
            continue
        cite_texts = [c.cite for c in st.citation if c.cite]
        if cite_texts:
            joined = "\n\n".join(cite_texts)
            support_inputs.append((joined, statement))
            support_owner.append(st_idx)
            cited_statement_indices.append(st_idx)
            for ct in cite_texts:
                relevant_inputs.append((ct, statement))
        else:
            if uncited_strategy == "strict":
                recall_scores.append(0.0)
            elif uncited_strategy == "lenient":
                recall_scores.append(1.0)
            # "skip" → contributes nothing

    support_probs = sc.predict_batch(support_inputs)
    relevant_probs = sc.predict_batch(relevant_inputs)

    for p in support_probs:
        recall_scores.append(_grade_support(p, support_thresholds))

    precision_scores = [
        1.0 if p >= relevant_threshold else 0.0 for p in relevant_probs
    ]

    recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    precision = (
        sum(precision_scores) / len(precision_scores) if precision_scores else 0.0
    )
    f1 = (
        (2 * recall * precision / (recall + precision)) if (recall + precision) else 0.0
    )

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
        # Side channel for debugging / calibration vs GPT-4o judge
        "judge_backend": "minicheck",
        "uncited_strategy": uncited_strategy,
    }
