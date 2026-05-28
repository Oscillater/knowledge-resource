"""Qwen2.5-7B-Instruct-AWQ via local vLLM, mirroring `qwen_api.py` behavior.

Same one-shot LongBench-Cite prompt and `<C{i}>` sentence numbering as the API
generator — swap the OpenAI client for a vLLM `LLM`. The model is loaded
lazily on first `.generate()` call so importing this module is side-effect
free (matters because pipeline.py constructs the generator at __post_init__
time even when the user never runs the GPU branch).

A single `QwenVLLMGenerator` owns its own vLLM engine; reuse one instance
across many samples to amortize the 15-30 s load.
"""

from __future__ import annotations

import os
from typing import Any

from src.data.schema import Chunk

from .base import Generator
from .qwen_api import _build_passage, _load_prompt


class QwenVLLMGenerator(Generator):
    def __init__(
        self,
        model_path: str | None = None,
        max_model_len: int = 131072,
        gpu_memory_utilization: float = 0.85,
        temperature: float = 1.0,
        max_tokens: int = 1024,
        quantization: str | None = "awq",
        dtype: str = "float16",
        enforce_eager: bool = True,
        trust_remote_code: bool = False,
        **engine_kwargs: Any,
    ) -> None:
        self.model_path = (
            model_path
            or os.environ.get("QWEN_VLLM_MODEL_PATH")
            or "Qwen/Qwen2.5-7B-Instruct-AWQ"
        )
        self.max_model_len = max_model_len
        self.gpu_memory_utilization = gpu_memory_utilization
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.quantization = quantization
        self.dtype = dtype
        self.enforce_eager = enforce_eager
        self.trust_remote_code = trust_remote_code
        self.engine_kwargs = engine_kwargs
        self._llm = None

    def _ensure_loaded(self) -> None:
        if self._llm is not None:
            return
        from vllm import LLM

        self._llm = LLM(
            model=self.model_path,
            quantization=self.quantization,
            dtype=self.dtype,
            max_model_len=self.max_model_len,
            gpu_memory_utilization=self.gpu_memory_utilization,
            enforce_eager=self.enforce_eager,
            trust_remote_code=self.trust_remote_code,
            **self.engine_kwargs,
        )

    def build_prompt(self, question: str, context: str) -> str:
        passage = _build_passage(context)
        return (
            _load_prompt()
            .replace("<<context>>", passage)
            .replace("<<question>>", question)
        )

    def generate(self, question: str, chunks: list[Chunk]) -> str:
        from vllm import SamplingParams

        self._ensure_loaded()
        assert self._llm is not None
        # Mirror qwen_api: pack full context as a single string, then build
        # the LongBench-Cite one-shot prompt around it.
        context = "".join(c.text for c in chunks)
        prompt = self.build_prompt(question, context)

        # Apply Qwen2.5 chat template via the engine's tokenizer so we go in as
        # `<|im_start|>user\n...\n<|im_end|>\n<|im_start|>assistant\n`. Without
        # this the AWQ chat model produces broken outputs.
        tok = self._llm.get_tokenizer()
        chat_prompt = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

        sp = SamplingParams(
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        outs = self._llm.generate([chat_prompt], sp, use_tqdm=False)
        out = outs[0].outputs[0].text or ""
        # Edge case from pred_one_shot.py:122-123
        if out.startswith("statement>"):
            out = "<" + out
        return out


def _maybe_set_visible_devices() -> None:
    """Honor CUDA_VISIBLE_DEVICES if user wants a specific GPU."""
    # Intentionally a no-op; documented hook for future test fixtures.
    _ = os.environ.get("CUDA_VISIBLE_DEVICES")
