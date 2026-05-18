"""LongCite-llama3.1-8b via local vLLM.

The model is a standard `LlamaForCausalLM` (32 layers, 4096 hidden, RoPE-llama3
scaling to 131072 ctx) shipped with a custom GLM-style TikTokenizer that
predates the HF chat-template API. Inference therefore uses
`tokenizer.build_chat_input(...)` to obtain `prompt_token_ids`, and stops on
`<|user|>` / `<|observation|>` in addition to EOS — mirroring the vendored
`vllm_inference.py` recipe.

The prompt format is the LongCite **zero-shot** template (see
`query_longcite`); this is intentionally different from the LongBench-Cite
one-shot template used by the Qwen baseline.

Output is the raw `<statement>...<cite>[a-b][c-d]</cite></statement>` string
so the existing pipeline `postprocess` can handle it identically to the
Qwen path.
"""

from __future__ import annotations

import os
from typing import Any

from src.data.schema import Chunk
from src.utils.text_split import text_split_by_punctuation

from .base import Generator

_LONGCITE_TEMPLATE = (
    "Please answer the user's question based on the following document. "
    "When a sentence S in your response uses information from some chunks "
    "in the document (i.e., <C{{s1}}>-<C_{{e1}}>, <C{{s2}}>-<C{{e2}}>, ...), "
    "please append these chunk numbers to S in the format "
    '"<statement>{{S}}<cite>[{{s1}}-{{e1}}][{{s2}}-{{e2}}]...</cite></statement>". '
    "You must answer in the same language as the user's question.\n\n"
    "[Document Start]\n{context}\n[Document End]\n\n{question}"
)


def _build_passage(context: str) -> str:
    sents = text_split_by_punctuation(context, return_dict=True)
    if not sents:
        return context
    out = ""
    for i, c in enumerate(sents):
        st = c["start_idx"]
        ed = sents[i + 1]["start_idx"] if i < len(sents) - 1 else len(context)
        out += f"<C{i}>" + context[st:ed]
    return out


class LongCiteGenerator(Generator):
    def __init__(
        self,
        model_path: str | None = None,
        max_model_len: int = 131072,
        max_input_length: int = 128000,
        gpu_memory_utilization: float = 0.9,
        temperature: float = 0.95,
        top_p: float = 0.7,
        max_tokens: int = 1024,
        dtype: str = "bfloat16",
        trust_remote_code: bool = True,
        enforce_eager: bool = True,
        **engine_kwargs: Any,
    ) -> None:
        self.model_path = (
            model_path
            or os.environ.get("LONGCITE_MODEL_PATH")
            or "ZhipuAI/LongCite-llama3.1-8b"
        )
        self.max_model_len = max_model_len
        self.max_input_length = max_input_length
        self.gpu_memory_utilization = gpu_memory_utilization
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.dtype = dtype
        self.trust_remote_code = trust_remote_code
        self.enforce_eager = enforce_eager
        self.engine_kwargs = engine_kwargs
        self._llm = None
        self._tokenizer = None

    def _ensure_loaded(self) -> None:
        if self._llm is not None:
            return
        from vllm import LLM

        self._llm = LLM(
            model=self.model_path,
            dtype=self.dtype,
            trust_remote_code=self.trust_remote_code,
            max_model_len=self.max_model_len,
            gpu_memory_utilization=self.gpu_memory_utilization,
            enforce_eager=self.enforce_eager,
            **self.engine_kwargs,
        )
        self._tokenizer = self._llm.get_tokenizer()

    def build_prompt(self, question: str, context: str) -> str:
        passage = _build_passage(context)
        return _LONGCITE_TEMPLATE.format(context=passage, question=question)

    def _truncate_from_middle(self, prompt: str) -> str:
        """Mirror vllm_inference.py: keep first half + last half of tokens."""
        assert self._tokenizer is not None
        ids = self._tokenizer.encode(prompt, add_special_tokens=False)
        if len(ids) <= self.max_input_length:
            return prompt
        half = self.max_input_length // 2
        return self._tokenizer.decode(ids[:half], skip_special_tokens=True) + \
            self._tokenizer.decode(ids[-half:], skip_special_tokens=True)

    def generate(self, question: str, chunks: list[Chunk]) -> str:
        from vllm import SamplingParams

        self._ensure_loaded()
        assert self._llm is not None and self._tokenizer is not None

        context = "".join(c.text for c in chunks)
        prompt = self.build_prompt(question, context)
        prompt = self._truncate_from_middle(prompt)

        # GLM-style chat input: returns BatchEncoding with input_ids tensor.
        enc = self._tokenizer.build_chat_input(prompt, history=[], role="user")
        input_ids = enc.input_ids[0].tolist()

        eos_ids = [
            self._tokenizer.eos_token_id,
            self._tokenizer.get_command("<|user|>"),
            self._tokenizer.get_command("<|observation|>"),
        ]
        sp = SamplingParams(
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            stop_token_ids=eos_ids,
        )
        outs = self._llm.generate(
            sampling_params=sp, prompt_token_ids=[input_ids], use_tqdm=False
        )
        # vendored decode skips the trailing stop token.
        token_ids = list(outs[0].outputs[0].token_ids)
        if token_ids and token_ids[-1] in eos_ids:
            token_ids = token_ids[:-1]
        return self._tokenizer.decode(token_ids)
