"""ARC-JSD context attribution via vLLM token-level logprobs.

Faithful to the algorithm in Li et al. 2025 (arXiv:2505.16415, ICLR 2026):

    JSD(c_i) = Σ_{j=1..|R|} JSD( P(r_j | C, Q) || P(r_j | C\\c_i, Q) )

Where:
    C = full candidate context (concat of N candidate sentences)
    Q = query
    R = response (here: the atom text from D&A's decompose step)
    c_i = i-th candidate sentence to ABLATE

For each pair (atom, target chunk), we run **2 vLLM forwards**:
    full:    Context: c_1\\nc_2\\n...c_N \\n\\nQuery: q\\n\\nAnswer: R
    ablated: Context: c_1\\n...c_{i-1}\\nc_{i+1}...c_N \\n\\nQuery: q\\n\\nAnswer: R

We grab `prompt_logprobs=20` (top-20 per prompt-token), then slice the last
`|R|` token positions (these correspond to the R tokens — they are the
positions whose top-K distribution reflects "next-token after each R prefix
under the given context"). Sum union-support residual-bin JSD across them.

This differs from our prior (pre-2026-05-10) JSD spike, which only looked
at the first generated token after a (chunk + atom) prompt — that signal
turned out near-noise. ARC-JSD's token-summed version is much stronger.

Note: we reconstruct R from a DECODE of the model tokenizer's encoding
of `atom`, NOT from a sampled generation, so the R tokens are deterministic
across full vs ablated forwards (otherwise we'd be comparing different R's).
"""

from __future__ import annotations

import math
import os
from typing import Any

from .base import SignalScorer

_DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"
_TOP_LOGPROBS = 20
_PROMPT_TEMPLATE = "Context: {context}\n\nQuery: {query}\n\nAnswer: {response}"


def _logprobs_to_probs(lp_dict: dict[Any, Any]) -> dict[int, float]:
    """vLLM logprobs entry: {tok_id: Logprob(logprob=..., decoded_token=...)}."""
    out: dict[int, float] = {}
    if not lp_dict:
        return out
    for tok_id, lp in lp_dict.items():
        score = lp.logprob if hasattr(lp, "logprob") else float(lp)
        out[int(tok_id)] = math.exp(score)
    return out


def _jsd_at_token(lp_full: dict[Any, Any], lp_ablated: dict[Any, Any]) -> float:
    """Union-support residual-bin Jensen-Shannon divergence in [0, 1]
    (base-2 normalised) at a single token position."""
    p_a = _logprobs_to_probs(lp_full)
    p_b = _logprobs_to_probs(lp_ablated)
    if not p_a or not p_b:
        return 0.0
    union = set(p_a) | set(p_b)
    eps = 1e-12
    a_vec: list[float] = []
    b_vec: list[float] = []
    for tok in union:
        a_vec.append(p_a.get(tok, eps))
        b_vec.append(p_b.get(tok, eps))
    res_a = max(0.0, 1.0 - sum(p_a.values()))
    res_b = max(0.0, 1.0 - sum(p_b.values()))
    a_vec.append(res_a + eps)
    b_vec.append(res_b + eps)
    sa = sum(a_vec); sb = sum(b_vec)
    a_vec = [x / sa for x in a_vec]
    b_vec = [x / sb for x in b_vec]
    m_vec = [(a + b) / 2 for a, b in zip(a_vec, b_vec)]

    def _kl(p: list[float], q: list[float]) -> float:
        return sum(pi * (math.log(pi) - math.log(qi)) for pi, qi in zip(p, q) if pi > 0)

    js_nat = 0.5 * _kl(a_vec, m_vec) + 0.5 * _kl(b_vec, m_vec)
    js_b2 = js_nat / math.log(2)
    return float(min(1.0, max(0.0, js_b2)))


class VLLMJSD(SignalScorer):
    """ARC-JSD via vLLM. GPU-only.

    The bare `score(atom, chunk)` interface doesn't give us all candidate
    chunks needed for ablation, so use `score_batch_arcjsd(...)`."""

    def __init__(
        self,
        model_path: str | None = None,
        max_model_len: int = 4096,
        gpu_memory_utilization: float = 0.85,
        quantization: str | None = "awq",
        dtype: str = "float16",
        enforce_eager: bool = True,
        trust_remote_code: bool = False,
        tensor_parallel_size: int = 1,
        max_num_seqs: int | None = None,
        enable_chunked_prefill: bool = False,
        max_num_batched_tokens: int | None = None,
    ) -> None:
        self.model_path = (
            model_path
            or os.environ.get("VLLM_JSD_MODEL_PATH")
            or os.environ.get("QWEN_VLLM_MODEL_PATH")
            or _DEFAULT_MODEL
        )
        self.max_model_len = max_model_len
        self.gpu_memory_utilization = gpu_memory_utilization
        self.quantization = quantization
        self.dtype = dtype
        self.enforce_eager = enforce_eager
        self.trust_remote_code = trust_remote_code
        self.tensor_parallel_size = tensor_parallel_size
        self.max_num_seqs = max_num_seqs
        self.enable_chunked_prefill = enable_chunked_prefill
        self.max_num_batched_tokens = max_num_batched_tokens
        self._llm = None  # lazy
        self._tokenizer = None

    def _load(self):
        if self._llm is not None:
            return self._llm
        from vllm import LLM

        kwargs: dict[str, Any] = dict(
            model=self.model_path,
            max_model_len=self.max_model_len,
            gpu_memory_utilization=self.gpu_memory_utilization,
            dtype=self.dtype,
            tensor_parallel_size=self.tensor_parallel_size,
            enforce_eager=self.enforce_eager,
            trust_remote_code=self.trust_remote_code,
        )
        if self.quantization:
            kwargs["quantization"] = self.quantization
        if self.max_num_seqs is not None:
            kwargs["max_num_seqs"] = self.max_num_seqs
        if self.enable_chunked_prefill:
            kwargs["enable_chunked_prefill"] = True
        if self.max_num_batched_tokens is not None:
            kwargs["max_num_batched_tokens"] = self.max_num_batched_tokens
        self._llm = LLM(**kwargs)
        self._tokenizer = self._llm.get_tokenizer()
        return self._llm

    def score(self, atom: str, chunk: str) -> float:  # noqa: D401
        raise NotImplementedError(
            "VLLMJSD needs (question, atom, all_candidates, target_idx); "
            "use score_arcjsd_batch(...) instead."
        )

    def _build_prompt(self, question: str, atom: str, candidates: list[str]) -> str:
        ctx = "\n".join(candidates)
        return _PROMPT_TEMPLATE.format(context=ctx, query=question, response=atom)

    def score_arcjsd_batch(
        self, items: list[tuple[str, str, list[str], int]]
    ) -> list[float]:
        """ARC-JSD batched scoring.

        items: list of (question, atom, candidates, target_idx).
            Each tuple: ablate `candidates[target_idx]`, compute Σ-JSD
            between full and ablated response logits over R tokens.

        Returns: list of JSD values, one per input tuple.
        """
        if not items:
            return []
        from vllm import SamplingParams

        llm = self._load()
        tokenizer = self._tokenizer

        # Build (full, ablated) prompt pairs and remember the atom token count
        # for each (so we know which suffix tokens to slice out of prompt_logprobs).
        prompts: list[str] = []
        atom_tok_lens: list[int] = []
        for q, atom, cands, t_idx in items:
            full_prompt = self._build_prompt(q, atom, cands)
            ablated_cands = cands[:t_idx] + cands[t_idx + 1:]
            ablated_prompt = self._build_prompt(q, atom, ablated_cands)
            prompts.append(full_prompt)
            prompts.append(ablated_prompt)
            atom_tok_len = len(tokenizer.encode(atom, add_special_tokens=False))
            atom_tok_lens.append(atom_tok_len)

        sp = SamplingParams(max_tokens=1, prompt_logprobs=_TOP_LOGPROBS, temperature=0.0)
        outputs = llm.generate(prompts, sp, use_tqdm=False)

        scores: list[float] = []
        for i in range(0, len(outputs), 2):
            o_full = outputs[i]
            o_ab = outputs[i + 1]
            # prompt_logprobs is a list[dict | None], one entry per prompt token.
            # Index 0 is None (no logprob for the very first token); the rest
            # are top-K dicts. We slice the LAST `atom_tok_len` entries —
            # those are the R-token positions.
            lp_full = o_full.prompt_logprobs or []
            lp_ab = o_ab.prompt_logprobs or []
            atom_n = atom_tok_lens[i // 2]
            if atom_n == 0 or len(lp_full) < atom_n or len(lp_ab) < atom_n:
                scores.append(0.0)
                continue
            full_tail = lp_full[-atom_n:]
            ab_tail = lp_ab[-atom_n:]
            jsd_sum = 0.0
            for d_full, d_ab in zip(full_tail, ab_tail):
                jsd_sum += _jsd_at_token(d_full or {}, d_ab or {})
            scores.append(float(jsd_sum))
        return scores
