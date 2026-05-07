"""Qwen via OpenAI-compatible endpoint, using the official LongBench-Cite
one-shot prompt for paper-faithful baseline reproduction.

Behavior mirrors `THUDM/LongCite/LongBench-Cite/pred_one_shot.py:104-125`:
  * Build context as ``"<C0>" + sent0 + "<C1>" + sent1 + ...`` using
    `text_split_by_punctuation`.
  * Substitute into the vendored `one_shot_prompt.txt` template.
  * Single user message; temperature=1.0; max_tokens=1024.
  * Repair `"statement>..."` (missing leading `<`) edge case.

The prompt template is vendored verbatim at
``src/generation/prompts/longbench_cite_one_shot.txt``.
"""

from __future__ import annotations

import os
from pathlib import Path

from src.data.schema import Chunk
from src.utils.text_split import text_split_by_punctuation

from .base import Generator

_PROMPT_PATH = Path(__file__).parent / "prompts" / "longbench_cite_one_shot.txt"
_PROMPT_TEMPLATE: str | None = None


def _load_prompt() -> str:
    global _PROMPT_TEMPLATE
    if _PROMPT_TEMPLATE is None:
        _PROMPT_TEMPLATE = _PROMPT_PATH.read_text(encoding="utf-8")
    return _PROMPT_TEMPLATE


def _build_passage(context: str) -> str:
    """Number sentences with `<Ci>` markers, mirroring pred_one_shot.py:109-114."""
    sents = text_split_by_punctuation(context, return_dict=True)
    if not sents:
        return context
    passage = ""
    for i, c in enumerate(sents):
        st, ed = c["start_idx"], c["end_idx"]
        ed = sents[i + 1]["start_idx"] if i < len(sents) - 1 else len(context)
        passage += f"<C{i}>" + context[st:ed]
    return passage


class QwenAPIGenerator(Generator):
    """OpenAI-compatible chat client (Qwen via yunwu by default)."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        env_key: str = "DASHSCOPE_API_KEY",
        timeout: float = 120.0,
        temperature: float = 1.0,
        max_tokens: int = 1024,
    ) -> None:
        self.base_url = (
            base_url
            or os.environ.get("YUNWU_BASE_URL")
            or "https://dashscope.aliyuncs.com/compatible-mode/v1"
        )
        self.model = (
            model
            or os.environ.get("QWEN_API_MODEL")
            or "qwen2.5-7b-instruct"
        )
        self.env_key = env_key
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens

    def build_prompt(self, question: str, context: str) -> str:
        passage = _build_passage(context)
        return (
            _load_prompt()
            .replace("<<context>>", passage)
            .replace("<<question>>", question)
        )

    def generate(self, question: str, chunks: list[Chunk]) -> str:
        from openai import OpenAI

        from src.telemetry.token_tracker import get_tracker

        api_key = os.environ.get("YUNWU_API_KEY") or os.environ.get(self.env_key)
        if not api_key:
            raise RuntimeError(
                f"Neither YUNWU_API_KEY nor {self.env_key} is set; "
                "QwenAPIGenerator requires an API key."
            )
        # Concatenate chunk texts as the context passed to the model. The
        # pipeline's `api` branch packs the full document into a single chunk,
        # so this matches the official full-context one-shot setting.
        context = "".join(c.text for c in chunks)
        prompt = self.build_prompt(question, context)

        client = OpenAI(api_key=api_key, base_url=self.base_url, timeout=self.timeout)
        resp = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        get_tracker().record_response(self.model, resp)
        out = resp.choices[0].message.content or ""
        # Edge case from pred_one_shot.py:122-123
        if out.startswith("statement>"):
            out = "<" + out
        return out
