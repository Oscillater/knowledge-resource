"""Qwen2.5-7B-Instruct via DashScope OpenAI-compatible endpoint.

Lazy-imports `openai` to keep the mock import path light.
"""

from __future__ import annotations

import os

from src.data.schema import Chunk

from .base import Generator

_PROMPT = """你是一位严谨的助手。请基于下面的材料回答问题，并对每条结论用方括号给出引用编号（例如 [c1]）。
仅使用材料中的信息，未提及内容请回答"材料未涵盖"。

问题：{question}

材料：
{context}

回答："""


class QwenAPIGenerator(Generator):
    """DashScope Qwen2.5-7B-Instruct (OpenAI-compatible)."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        env_key: str = "DASHSCOPE_API_KEY",
        timeout: float = 60.0,
    ) -> None:
        # Env-overridable: YUNWU_BASE_URL + YUNWU_API_KEY take precedence,
        # falling back to the per-vendor defaults / env_key for back-compat.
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

    def generate(self, question: str, chunks: list[Chunk]) -> str:
        from openai import OpenAI  # local import

        from src.telemetry.token_tracker import get_tracker

        api_key = os.environ.get("YUNWU_API_KEY") or os.environ.get(self.env_key)
        if not api_key:
            raise RuntimeError(
                f"Neither YUNWU_API_KEY nor {self.env_key} is set; "
                "QwenAPIGenerator requires an API key."
            )
        context = "\n".join(f"[{c.chunk_id}] {c.text}" for c in chunks)
        client = OpenAI(api_key=api_key, base_url=self.base_url, timeout=self.timeout)
        resp = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": _PROMPT.format(question=question, context=context)}],
            temperature=0.0,
        )
        get_tracker().record_response(self.model, resp)
        return resp.choices[0].message.content or ""
