"""End-to-end attribution pipeline.

Backend switch:
  * "mock"      — pure-CPU heuristics, no network. Default for Demo + tests.
  * "api"       — generator/decompose/NLI via cloud API; Sim via BGE; JSD still mock.
  * "local_gpu" — server stack (vLLM Qwen + DeBERTa NLI + real JSD). Phase S only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from src.attribution.decompose import Decomposer, LLMDecomposer, MockDecomposer
from src.attribution.fusion import DynamicFusion
from src.attribution.signals.base import SignalScorer
from src.attribution.signals.jsd import MockJSD
from src.attribution.signals.nli import LLMJudgeNLI, MockNLI
from src.attribution.signals.sim import BGESim, MockSim
from src.data.schema import Citation, Chunk, Prediction, Sample
from src.generation.base import Generator
from src.generation.mock_generator import MockGenerator
from src.generation.qwen_api import QwenAPIGenerator
from src.retrieval.base import Retriever
from src.retrieval.mock_retriever import MockRetriever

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
            # Sim still mock-friendly (BGE needs cpu-models extra). Defer the
            # heavy import until index/score is actually called.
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
        # JSD always mock in Phase L.
        self.jsd = MockJSD()
        self.fusion = DynamicFusion()

    def run(self, sample: Sample) -> Prediction:
        # 1. Retrieve.
        self.retriever.index(sample.docs)
        chunks: list[Chunk] = self.retriever.retrieve(sample.question, k=self.top_k)

        # 2. Generate (or reuse provided answer).
        answer = sample.answer or self.generator.generate(sample.question, chunks)

        # 3. Decompose into atomic facts.
        atoms = self.decomposer.decompose(answer)

        # 4. Score each (atom, chunk) and fuse.
        cits: list[Citation] = []
        for atom in atoms:
            kept: list[str] = []
            for c in chunks:
                signals = {
                    "sim": float(self.sim.score(atom.text, c.text)),
                    "nli": float(self.nli.score(atom.text, c.text)),
                    "jsd": float(self.jsd.score(atom.text, c.text)),
                }
                score, _ = self.fusion.fuse(signals)
                if score >= self.decision_threshold:
                    kept.append(c.chunk_id)
            if kept:
                cits.append(Citation(chunk_ids=kept, atom_id=atom.atom_id))

        return Prediction(
            sample_id=sample.sample_id,
            predicted_citations=cits,
            scores={"answer_len": float(len(answer)), "n_atoms": float(len(atoms))},
        )
