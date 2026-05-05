"""Mock paraphraser for the L1 paraphrase robustness test set.

Three transformation kinds (matching plan.md §5.1 / §5.3):
  - synonym    : 同义改写 — dictionary substitution
  - compress   : 压缩改写 — drop modifiers, keep skeleton
  - inference  : 推理型   — combine 2 sentences with a connective

`MockParaphraser` is deterministic and rule-based; the real `LLMParaphraser`
will replace it once the API key lands. Both share the `Paraphraser`
Protocol so callers don't change.

CLI:
    python -m src.data.paraphrase_mock --in <raw_jsonl> --out <out_jsonl> [--n 70]
"""

from __future__ import annotations

import argparse
import os
import random
import re
from pathlib import Path
from typing import Iterable, Literal, Protocol, runtime_checkable

from .schema import Citation, Doc, Sample, dump_jsonl

Kind = Literal["synonym", "compress", "inference"]


# ---------------------------------------------------------------------------
# Seed dictionaries
# ---------------------------------------------------------------------------

SYNONYM_DICT: dict[str, str] = {
    "显著": "明显",
    "提升": "提高",
    "下降": "降低",
    "方法": "途径",
    "实验": "测试",
    "证明": "表明",
    "重要": "关键",
    "结果": "结论",
    "性能": "表现",
    "准确率": "精度",
    "模型": "系统",
    "训练": "学习",
    "数据": "资料",
    "改进": "优化",
    "因此": "所以",
    "然而": "但是",
    "包括": "涵盖",
    "使用": "采用",
    "需要": "要求",
    "开发": "研发",
    "评估": "测评",
    "生成": "产出",
    "检索": "查找",
    "文档": "文件",
    "分析": "解析",
    "实现": "完成",
    "设计": "构思",
    "验证": "确认",
    "提出": "给出",
    "支持": "支撑",
}

# 修饰词，压缩时整体删除
MODIFIERS = {
    "非常",
    "十分",
    "极其",
    "相当",
    "比较",
    "较为",
    "略微",
    "稍微",
    "完全",
    "几乎",
    "基本",
    "大致",
    "大约",
    "明显",
    "显著",
    "充分",
}

INFERENCE_CONNECTIVES = ["因此，", "这意味着，", "由此可知，", "从而，", "所以，"]

SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?])")


# ---------------------------------------------------------------------------
# Protocol + implementations
# ---------------------------------------------------------------------------

@runtime_checkable
class Paraphraser(Protocol):
    def paraphrase(self, text: str, kind: Kind) -> str: ...


class MockParaphraser:
    """Deterministic rule-based paraphraser. Pure-CPU, no network."""

    def __init__(self, seed: int = 0):
        self._rng = random.Random(seed)

    # --- public api -------------------------------------------------------

    def paraphrase(self, text: str, kind: Kind) -> str:
        if kind == "synonym":
            return self._synonym(text)
        if kind == "compress":
            return self._compress(text)
        if kind == "inference":
            return self._inference(text)
        raise ValueError(f"unknown kind: {kind}")

    # --- internals --------------------------------------------------------

    def _synonym(self, text: str) -> str:
        out = text
        for src, tgt in SYNONYM_DICT.items():
            out = out.replace(src, tgt)
        return out or text

    def _compress(self, text: str) -> str:
        sents = [s for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
        kept: list[str] = []
        for s in sents:
            for m in MODIFIERS:
                s = s.replace(m, "")
            # drop bracketed asides like （xxx）or (xxx)
            s = re.sub(r"[（(][^)）]*[)）]", "", s)
            kept.append(s.strip())
        # if 2+ sentences, keep first + last only
        if len(kept) >= 2:
            kept = [kept[0], kept[-1]]
        return "".join(kept)

    def _inference(self, text: str) -> str:
        sents = [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
        if len(sents) < 2:
            # synthesize a one-sentence inference: prepend connective
            conn = self._rng.choice(INFERENCE_CONNECTIVES)
            return f"{conn}{text.strip()}"
        a, b = sents[0], sents[-1]
        conn = self._rng.choice(INFERENCE_CONNECTIVES)
        return f"{a} {conn}{b}"


class LLMParaphraser:
    """API-backed paraphraser via OpenAI-compatible endpoint (Yunwu / Claude / GPT-4o).

    Reads ``YUNWU_API_KEY`` + ``YUNWU_BASE_URL`` (or ``env_key`` fallback). Three
    prompt templates, one per kind. Network calls are lazy — constructing this
    object never hits the wire, so unit tests can import it freely.
    """

    PROMPTS: dict[str, str] = {
        "synonym": (
            "请用同义改写下面这段中文文本：保持原意与事实不变，但替换词汇、调整语序，"
            "整体长度与原文相近。只输出改写后的文本，不要解释。\n\n原文：\n{text}\n"
        ),
        "compress": (
            "请将下面这段中文文本压缩到 50% 以内，去除修饰语与冗余信息，保留核心事实。"
            "只输出压缩后的文本，不要解释。\n\n原文：\n{text}\n"
        ),
        "inference": (
            "请基于下面这段中文文本，写一句承接性的推理结论：用「因此」「这意味着」"
            "「由此可知」之类的连接词把原文事实重新组织成 1-2 句新表述，可以隐含原文未"
            "明说但显然成立的结论。只输出新表述，不要解释。\n\n原文：\n{text}\n"
        ),
    }

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        env_key: str = "OPENAI_API_KEY",
        timeout: float = 30.0,
    ):
        self.base_url = base_url or os.environ.get("YUNWU_BASE_URL")
        self.model = (
            model
            or os.environ.get("PARAPHRASE_MODEL")
            or "gpt-4o-mini"
        )
        self.env_key = env_key
        self.timeout = timeout

    def paraphrase(self, text: str, kind: Kind) -> str:
        from openai import OpenAI  # lazy import

        from src.telemetry.token_tracker import get_tracker

        if kind not in self.PROMPTS:
            raise ValueError(f"unknown kind: {kind}")
        api_key = os.environ.get("YUNWU_API_KEY") or os.environ.get(self.env_key)
        if not api_key:
            raise RuntimeError(
                f"Neither YUNWU_API_KEY nor {self.env_key} is set; "
                "LLMParaphraser requires an API key."
            )
        client = OpenAI(api_key=api_key, base_url=self.base_url, timeout=self.timeout)
        resp = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": self.PROMPTS[kind].format(text=text)}],
            temperature=0.3,
        )
        get_tracker().record_response(self.model, resp)
        out = (resp.choices[0].message.content or "").strip()
        return out or text  # never silently return empty


# ---------------------------------------------------------------------------
# Test-set builder
# ---------------------------------------------------------------------------

SEED_TEXTS: list[str] = [
    "大模型在知识问答中无法判断回答来源是否可靠。现有溯源方法在改写场景下准确率显著下降。",
    "BM25 是一种经典的检索方法。它依赖词频统计，对改写不鲁棒。",
    "Qwen2.5-7B 是阿里开源的对话模型。它支持长上下文输入。",
    "JSD 通过比较遮挡前后的输出分布来归因。这种方法无需梯度计算。",
    "原子事实分解将长回答拆分为不可再分的事实。这有助于细粒度溯源。",
    "NLI 模型可以判断蕴含关系。它在改写场景下优于表面匹配。",
    "BGE-small 是一个轻量级中文嵌入模型。它在 CPU 上也能运行。",
    "DeBERTa-v3 在 NLI 任务上表现出色。它的参数量较少但效果好。",
    "LongCite 通过监督微调让模型生成句子级引用。它在引用质量上超过 GPT-4o。",
    "动态权重策略针对不同改写类型自适应调整信号组合。这避免了无效计算。",
    "检索增强生成可以显著提升回答的准确性。它依赖高质量的检索结果。",
    "vLLM 是高效的推理引擎。它支持连续批处理和分页注意力。",
    "AWQ 量化能降低模型显存占用。它在 7B 模型上几乎无损精度。",
    "Gradio 是快速搭建 Demo 的前端框架。它适合机器学习项目。",
    "三色标注（绿/黄/红）能直观展示溯源置信度。这提升了用户体验。",
    "改写测试集包括同义、压缩、推理三类。每类至少 70 条样本。",
    "评估指标包括精确率、召回率、F1。这些是信息检索的标准指标。",
    "失败案例分析有助于发现系统的薄弱环节。它指导后续改进方向。",
    "上下文消融可以检测模型对特定片段的依赖程度。这是 SelfCite 的核心思想。",
    "源片段选择和回答生成可以解耦。这使得归因管线对任意生成模型有效。",
]


def build_mock_testset(
    seeds: Iterable[str] | None = None,
    n_per_kind: int = 70,
    out_path: str | Path | None = None,
    seed: int = 0,
    paraphraser: "Paraphraser | None" = None,
) -> list[Sample]:
    """Build a paraphrase test set from seed texts.

    For each kind we cycle through `seeds` until reaching `n_per_kind` samples.
    Each sample's gold_citations point at the source chunk so downstream
    eval can compare predictions against the seed paragraph.

    `paraphraser` defaults to a fresh `MockParaphraser`; pass `LLMParaphraser()`
    to drive the API-backed engine.
    """
    seed_list = list(seeds) if seeds is not None else SEED_TEXTS
    if not seed_list:
        raise ValueError("seeds must be non-empty")

    # paraphrase kind → schema Relation
    KIND_TO_RELATION = {
        "synonym": "quotation",
        "compress": "compression",
        "inference": "inference",
    }
    pp: Paraphraser = paraphraser if paraphraser is not None else MockParaphraser(seed=seed)
    samples: list[Sample] = []
    for kind in ("synonym", "compress", "inference"):
        for i in range(n_per_kind):
            src = seed_list[i % len(seed_list)]
            doc_id = f"{kind}::d{i}"
            chunk_id = f"{doc_id}::c0"
            doc = Doc(doc_id=doc_id, title="", text=src)
            from .schema import Chunk

            doc.chunks = [Chunk(chunk_id=chunk_id, doc_id=doc_id, text=src, span=(0, len(src)))]
            answer = pp.paraphrase(src, kind)  # type: ignore[arg-type]
            samples.append(
                Sample(
                    sample_id=f"{kind}-{i:03d}",
                    question=f"请简要复述: {src[:20]}...",
                    docs=[doc],
                    answer=answer,
                    gold_citations=[
                        Citation(chunk_ids=[chunk_id], relation=KIND_TO_RELATION[kind])  # type: ignore[arg-type]
                    ],
                )
            )

    if out_path is not None:
        dump_jsonl(samples, out_path)
    return samples


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="in_path", default=None, help="optional seed JSONL (one text per line via 'text' field)")
    p.add_argument("--out", dest="out_path", required=True)
    p.add_argument("--n", type=int, default=70, help="samples per kind")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--engine",
        choices=("mock", "llm"),
        default="mock",
        help="mock = rule-based (default); llm = LLMParaphraser via YUNWU_API_KEY",
    )
    args = p.parse_args()

    seeds: list[str] | None = None
    if args.in_path:
        import json as _json

        seeds = []
        for line in Path(args.in_path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = _json.loads(line)
                seeds.append(obj.get("text") or obj.get("answer") or line)
            except Exception:
                seeds.append(line)

    pp: Paraphraser
    if args.engine == "llm":
        pp = LLMParaphraser()
    else:
        pp = MockParaphraser(seed=args.seed)
    samples = build_mock_testset(
        seeds=seeds,
        n_per_kind=args.n,
        out_path=args.out_path,
        seed=args.seed,
        paraphraser=pp,
    )
    print(f"wrote {len(samples)} samples to {args.out_path}  (engine={args.engine})")


if __name__ == "__main__":
    _main()
