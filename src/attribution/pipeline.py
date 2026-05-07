"""End-to-end attribution pipeline.

Backend switch:
  * "mock"      — pure-CPU heuristics, no network. Default for Demo + tests.
  * "api"       — generator/decompose/NLI via cloud API; Sim via BGE; JSD still mock.
  * "local_gpu" — server stack (vLLM Qwen + DeBERTa NLI + real JSD). Phase S only.

Output format aligns with the official LongBench-Cite prediction record
(`pred_sft.py:40-48`): `{idx, dataset, query, answer, few_shot_scores,
prediction (raw), statements (postprocessed)}`.

D&A signal fusion is temporarily disabled here while we reproduce the official
baseline. Re-enabling on the new Statement format is a follow-up
(see plan: "Statement-format fusion").
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from src.attribution.decompose import Decomposer, LLMDecomposer, MockDecomposer
from src.attribution.fusion import DynamicFusion
from src.attribution.postprocess import postprocess
from src.attribution.signals.base import SignalScorer
from src.attribution.signals.jsd import MockJSD
from src.attribution.signals.nli import LLMJudgeNLI, MockNLI
from src.attribution.signals.sim import BGESim, MockSim
from src.data.schema import Chunk, Prediction, Sample, Statement
from src.generation.base import Generator
from src.generation.mock_generator import MockGenerator
from src.generation.qwen_api import QwenAPIGenerator
from src.retrieval.base import Retriever
from src.retrieval.mock_retriever import MockRetriever
from src.utils.text_split import text_split_by_punctuation

Backend = Literal["mock", "api", "local_gpu"]


@dataclass
class Pipeline:
    compute_backend: Backend = "mock"
    top_k: int = 5
    decision_threshold: float = 0.3

    retriever: Retriever = field(init=False)
    generator: Generator = field(init=False)
    decomposer: Decomposer = field(init=False)
    sim: SignalScorer = field(init=False)
    nli: SignalScorer = field(init=False)
    jsd: SignalScorer = field(init=False)
    fusion: DynamicFusion = field(init=False)

    def __post_init__(self) -> None:
        b = self.compute_backend
        if b == "mock":
            self.retriever = MockRetriever()
            self.generator = MockGenerator()
            self.decomposer = MockDecomposer()
            self.sim = MockSim()
            self.nli = MockNLI()
        elif b == "api":
            self.retriever = MockRetriever()
            self.generator = QwenAPIGenerator()
            self.decomposer = LLMDecomposer()
            self.sim = BGESim()
            self.nli = LLMJudgeNLI()
        elif b == "local_gpu":
            raise NotImplementedError(
                "local_gpu backend is server-only; see Phase S1/S2 in TODO.md."
            )
        else:
            raise ValueError(f"unknown compute_backend: {b!r}")
        self.jsd = MockJSD()
        self.fusion = DynamicFusion()

    def run(self, sample: Sample) -> Prediction:
        # 1. Build context + chunks.
        if self.compute_backend == "api" and sample.docs:
            # Official LongBench-Cite one-shot path: feed the full document.
            full = sample.docs[0]
            context = full.text
            chunks = [
                Chunk(
                    chunk_id=f"{full.doc_id}::full",
                    doc_id=full.doc_id,
                    text=context,
                    span=(0, len(context)),
                )
            ]
        else:
            self.retriever.index(sample.docs)
            chunks = self.retriever.retrieve(sample.question, k=self.top_k)
            context = "".join(c.text for c in chunks)

        # 2. Generate raw answer with `<statement>...<cite>[s-e]</cite></statement>`.
        raw = self.generator.generate(sample.question, chunks)

        # 3. Postprocess into official statements list.
        sents_raw = text_split_by_punctuation(context, return_dict=True)
        # Tag each sentence with `c_idx` (already set by text_split) — postprocess
        # only requires `start_idx / end_idx / content / c_idx`.
        try:
            statements_raw = postprocess(raw, context, sents_raw)
        except Exception:
            statements_raw = []

        statements = [Statement(**s) for s in statements_raw]

        meta = sample.meta or {}
        return Prediction(
            sample_id=sample.sample_id,
            idx=int(meta.get("idx", 0)),
            dataset=str(meta.get("dataset", "")),
            query=sample.question,
            answer=sample.answer or "",
            few_shot_scores=meta.get("few_shot_scores", []) or [],
            prediction=raw,
            statements=statements,
        )
