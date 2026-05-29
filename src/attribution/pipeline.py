"""End-to-end attribution pipeline.

Backend switch:
  * "mock"      — pure-CPU heuristics, no network. Default for Demo + tests.
  * "api"       — generator/decompose/NLI via cloud API; Sim via BGE; JSD still mock.
  * "local_gpu" — vLLM server stack (Qwen / LongCite-8B) + BGE Sim + LLM-judge NLI.

Mode switch (orthogonal to backend):
  * "lac_s" — official LongBench-Cite one-pass baseline (generator emits
              `<statement><cite>...</cite></statement>` directly; postprocess
              into Statement list). This is the paper-comparison reference.
  * "dna"   — D&A post-hoc refinement: take LAC-S statements, decompose each
              into atoms, score atoms × sentence-level chunks via the three
              signals, fuse, and rewrite `statement.citation`. JSD is mocked
              until Phase S2; weights are zero-JSD'd here to avoid noise.

Output format aligns with the official LongBench-Cite prediction record
(`pred_sft.py:40-48`): `{idx, dataset, query, answer, few_shot_scores,
prediction (raw), statements (postprocessed)}`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from src.attribution.decompose import Decomposer, LLMDecomposer, MockDecomposer
from src.attribution.fusion import DynamicFusion, FusionWeights
from src.attribution.postprocess import postprocess
from src.attribution.signals.base import SignalScorer
from src.attribution.signals.jsd import MockJSD
from src.attribution.signals.nli import LLMJudgeNLI, MockNLI
from src.attribution.signals.sim import BGESim, MockSim
from src.data.schema import Chunk, Citation, CitationSpan, Prediction, Sample, Statement
from src.generation.base import Generator
from src.generation.mock_generator import MockGenerator
from src.generation.qwen_api import QwenAPIGenerator
from src.retrieval.base import Retriever
from src.retrieval.mock_retriever import MockRetriever
from src.utils.text_split import text_split_by_punctuation

Backend = Literal["mock", "api", "local_gpu"]
Mode = Literal["lac_s", "dna", "post_lcs", "bm25", "bge", "block_dna", "block_listwise"]
GeneratorName = Literal["qwen_vllm", "longcite"]

# D&A short-term fusion weights: zero JSD until Phase S2 ships real JSD via
# vLLM hooks. MockJSD is a hash-based placeholder and would otherwise pollute
# scores. Restore `FusionWeights()` defaults once real JSD lands.
_DNA_NO_JSD_WEIGHTS = FusionWeights(
    balanced=(0.5, 0.5, 0.0),
    nli_dominant=(0.2, 0.8, 0.0),
    jsd_dominant=(0.5, 0.5, 0.0),
)

# BGE pre-filter cap per atom before invoking the (expensive) NLI signal.
_DNA_TOPK_PER_ATOM_DEFAULT = 10
# Default max citations per statement; can be overridden via Pipeline field.
# Was 3 historically; lowered to 2 because "intro / transition" statements were
# being padded with garbage cites (badcase F5: forced top-3 dilution).
_DNA_MAX_CITES_PER_STATEMENT_DEFAULT = 2

# Dominant-signal → relation mapping. The signal that contributes most to a
# selected (atom, cand) pair labels the resulting cite. Lets D&A produce
# TROVE-style relation predictions for free, with no extra LLM judge call.
_SIG_TO_RELATION: dict[str, str] = {
    "sim": "quotation",
    "nli": "compression",
    "jsd": "inference",
}


@dataclass
class Pipeline:
    compute_backend: Backend = "mock"
    mode: Mode = "lac_s"
    # Only consulted when compute_backend == "local_gpu". Picks which vLLM
    # generator to load. Ignored for mock/api.
    generator_name: GeneratorName = "longcite"
    top_k: int = 5
    decision_threshold: float = 0.5
    # Max cites D&A may emit per statement. Defaults to 2 (raised from old 3)
    # because the previous default was over-citing intro statements with garbage.
    # Set higher if your dataset has many multi-fact dense statements.
    max_cites_per_statement: int = _DNA_MAX_CITES_PER_STATEMENT_DEFAULT
    # BGE pre-filter top-K per atom. Higher = better recall ceiling but more
    # NLI judge calls (cost scales linearly). On WiCE we found 10 caps gold
    # recall at 24%; raising to 50 buys ~5x more candidates per atom.
    topk_per_atom: int = _DNA_TOPK_PER_ATOM_DEFAULT
    # block_dna mode: candidate unit is a sliding-window block (window sentences,
    # overlap shared with neighbours). 0-cost validation of "block retrieval"
    # idea; if it works we'll upgrade to LLM-based semantic segmentation.
    block_window: int = 5
    block_overlap: int = 2
    # Optional sink for per-statement D&A trace records (atoms, top-K candidates,
    # signal scores, fusion verdict). Pass an empty list and inspect after run().
    debug_log: list | None = None

    retriever: Retriever = field(init=False)
    generator: Generator = field(init=False)
    decomposer: Decomposer = field(init=False)
    sim: SignalScorer = field(init=False)
    nli: SignalScorer = field(init=False)
    jsd: SignalScorer = field(init=False)
    fusion: DynamicFusion = field(init=False)

    def __post_init__(self) -> None:
        # Side channel for relation labels produced by `_refine_with_dna` /
        # `_refine_sim_only`; consumed by `run()` when materializing
        # `predicted_citations`. Reset at the top of each `run()` call.
        self._last_relations: dict[tuple[int, int], str] = {}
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
            # bm25 mode replaces sim with a BM25-backed scorer; bge mode keeps
            # BGE. NLI/decomposer aren't used by sim-only modes but are cheap to
            # construct (lazy load), so we keep them around for symmetry.
            if self.mode == "bm25":
                from src.attribution.signals.sim import BM25Sim
                self.sim = BM25Sim()
            else:
                self.sim = BGESim()
            self.nli = LLMJudgeNLI()
        elif b == "local_gpu":
            # vLLM imports are local: importing them at module top would force
            # everyone (incl. CPU-only dev boxes) to have CUDA/vLLM installed.
            from src.generation.longcite import LongCiteGenerator
            from src.generation.qwen_vllm import QwenVLLMGenerator

            self.retriever = MockRetriever()
            if self.generator_name == "qwen_vllm":
                self.generator = QwenVLLMGenerator()
            elif self.generator_name == "longcite":
                self.generator = LongCiteGenerator()
            else:
                raise ValueError(f"unknown generator_name: {self.generator_name!r}")
            self.decomposer = LLMDecomposer()
            if self.mode == "bm25":
                from src.attribution.signals.sim import BM25Sim
                self.sim = BM25Sim()
            else:
                self.sim = BGESim()
            self.nli = LLMJudgeNLI()
        else:
            raise ValueError(f"unknown compute_backend: {b!r}")
        self.jsd = MockJSD()
        weights = _DNA_NO_JSD_WEIGHTS if self.mode in ("dna", "post_lcs", "block_dna", "block_listwise") else FusionWeights()
        self.fusion = DynamicFusion(weights=weights)

    def run(self, sample: Sample, prebuilt: Prediction | None = None) -> Prediction:
        # Per-run side channel: (st_idx, sent_c_idx) -> relation literal. Filled
        # by `_refine_with_dna` / `_refine_sim_only`; consumed below when
        # materializing `predicted_citations`. Reset per call.
        self._last_relations: dict[tuple[int, int], str] = {}

        # 1. Build context + chunks.
        if self.compute_backend in ("api", "local_gpu") and sample.docs:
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

        sents_raw = text_split_by_punctuation(context, return_dict=True)

        # TROVE / WiCE samples ship sentence-level chunks already, each carrying
        # a stable `<dataset>::sent::<idx>` chunk_id. Bypass punctuation splitting
        # (chunks are pre-split; concatenating loses chunk boundaries) and use
        # the input chunks directly. Also build a c_idx → chunk_id map so
        # `predicted_citations` round-trips to the gold key format. Other
        # datasets fall back to synthetic `sent::N`.
        chunk_id_by_cidx: dict[int, str] = {}
        if str(sample.meta.get("dataset", "")) in ("trove", "wice") and sample.docs:
            flat_chunks = [ch for d in sample.docs for ch in d.chunks]
            if flat_chunks:
                sents_raw = []
                cursor = 0
                for c_idx, ch in enumerate(flat_chunks):
                    text = ch.text
                    sents_raw.append(
                        {
                            "c_idx": c_idx,
                            "content": text,
                            "start_idx": cursor,
                            "end_idx": cursor + len(text),
                        }
                    )
                    cursor += len(text)
                    chunk_id_by_cidx[c_idx] = ch.chunk_id

        # block_dna mode: replace per-sentence candidates with sliding-window
        # blocks. Preserves a parallel lookup so cite materialization can expand
        # one selected block back to its underlying chunk_ids.
        block_members_by_cidx: dict[int, list[int]] | None = None
        if self.mode in ("block_dna", "block_listwise"):
            from src.utils.block_split import build_sliding_blocks
            blocks = build_sliding_blocks(
                sents_raw,
                window=self.block_window,
                overlap=self.block_overlap,
            )
            if blocks:
                block_members_by_cidx = {
                    b["c_idx"]: b["block_member_cidxs"] for b in blocks
                }
                sents_raw = blocks

        if prebuilt is not None:
            # Reuse a previous run's generator output + parsed statements (e.g.
            # LAC-S baseline preds). Keeps D&A refinement on a fixed input,
            # avoiding stochastic generator drift between runs.
            raw = prebuilt.prediction
            statements = list(prebuilt.statements)
        elif sample.answer and self.mode in ("dna", "post_lcs", "bm25", "bge", "block_dna", "block_listwise"):
            # External-answer path: paraphrase test set provides `sample.answer`
            # as the (already-finalized) text to attribute. Skip generator;
            # sentence-split the answer into Statement records with empty cite,
            # then let refinement select chunks.
            raw = sample.answer
            ans_sents = text_split_by_punctuation(sample.answer, return_dict=True)
            statements = [Statement(statement=s["content"]) for s in ans_sents if s["content"].strip()]
        else:
            # 2. Generate raw answer with `<statement>...<cite>[s-e]</cite></statement>`.
            raw = self.generator.generate(sample.question, chunks)

            # 3. Postprocess into official statements list.
            try:
                statements_raw = postprocess(raw, context, sents_raw)
            except Exception:
                statements_raw = []

            statements = [Statement(**s) for s in statements_raw]

        # 4. Refine citations per statement.
        # - dna / post_lcs / block_dna: BGE pre-filter + LLM-NLI fusion
        #   (post_lcs skips decompose; block_dna uses block-sized candidates)
        # - bm25 / bge: sim-only top-K, no NLI no decompose
        if self.mode == "block_listwise" and statements:
            statements = self._refine_listwise(statements, sents_raw)
        elif self.mode in ("dna", "post_lcs", "block_dna") and statements:
            statements = self._refine_with_dna(statements, sents_raw)
        elif self.mode in ("bm25", "bge") and statements:
            statements = self._refine_sim_only(statements, sents_raw)

        meta = sample.meta or {}
        # Materialize per-(statement, sent) Citation records, attaching the
        # dominant-signal-derived relation when D&A produced one. One Citation
        # per cite (instead of collapsing into a single multi-chunk Citation)
        # so the TROVE-style scorer can match relation labels per chunk.
        def _chunk_ids_for(c_idx: int) -> list[str]:
            # block_dna mode: one selected block → list of underlying sentence
            # chunk_ids so PRF/wice scorers can match per chunk.
            if block_members_by_cidx is not None:
                members = block_members_by_cidx.get(c_idx, [c_idx])
                return [chunk_id_by_cidx.get(m, f"sent::{m}") for m in members]
            return [chunk_id_by_cidx.get(c_idx, f"sent::{c_idx}")]

        pred_cites: list[Citation] = []
        for st_idx, st in enumerate(statements):
            for c in st.citation:
                rel = self._last_relations.get((st_idx, int(c.st_sent)), "quotation")
                pred_cites.append(
                    Citation(
                        chunk_ids=_chunk_ids_for(int(c.st_sent)),
                        relation=rel,
                    )
                )
        return Prediction(
            sample_id=sample.sample_id,
            idx=int(meta.get("idx", 0)),
            dataset=str(meta.get("dataset", "")),
            query=sample.question,
            answer=sample.answer or "",
            few_shot_scores=meta.get("few_shot_scores", []) or [],
            prediction=raw,
            statements=statements,
            predicted_citations=pred_cites,
        )

    # ------------------------------------------------------------------
    # D&A refinement
    # ------------------------------------------------------------------

    def _refine_with_dna(
        self, statements: list[Statement], sents: list[dict]
    ) -> list[Statement]:
        """For each statement, decompose into atoms, score atoms vs sentence
        chunks (Sim → NLI → JSD → Fusion), and rewrite `statement.citation`.

        Uses BGE-Sim as a cheap pre-filter (top-K per atom) so the LLM-judge
        NLI is only called O(n_atom × K) times, not O(n_atom × n_sent).

        Selection: keep `c_idx → max_fusion_score` across atoms (a sentence
        supporting *any* atom counts), then output the top-N by score. The
        judge's `need_citation` prompt handles transition statements that
        end up with `citation=[]`.
        """
        if not sents:
            return statements

        cand_texts = [s["content"] for s in sents]
        n_sent = len(cand_texts)

        out: list[Statement] = []
        for st_idx, st in enumerate(statements):
            if self.mode == "post_lcs":
                # post-LC-S: skip decomposition, score the whole statement
                # against candidate sentences directly. Rest of the fusion
                # path (BGE pre-filter → NLI → fuse → select) is identical.
                from src.data.schema import AtomicFact
                atoms = [AtomicFact(atom_id=f"stmt-{st_idx}", text=st.statement)]
            else:
                atoms = self.decomposer.decompose(st.statement)
            if not atoms:
                # Decomposer gave up (e.g. statement too short) — keep
                # whatever LAC-S found rather than wiping cites.
                out.append(st)
                if self.debug_log is not None:
                    self.debug_log.append(
                        {
                            "stmt_idx": st_idx,
                            "stmt_text": st.statement,
                            "atoms": [],
                            "topk_per_atom": [],
                            "selected": [
                                {"c_idx": c.st_sent, "score": None, "cite": c.cite}
                                for c in st.citation
                            ],
                            "fallback": "decomposer_empty_keep_lacs",
                        }
                    )
                continue

            atom_texts = [a.text for a in atoms]
            sim_mat = self.sim.score_batch(atom_texts, cand_texts)
            sim_mat = np.asarray(sim_mat, dtype=np.float32)

            # (1) Collect all (atom_idx, c_idx) candidate pairs after BGE pre-filter.
            k = min(self.topk_per_atom, n_sent)
            pairs: list[tuple[int, int]] = []
            cand_idx_per_atom: list[list[int]] = []
            for i in range(len(atoms)):
                row = sim_mat[i]
                if k >= n_sent:
                    cand_idx = list(range(n_sent))
                else:
                    # argpartition is O(n) vs argsort O(n log n) — n_sent can be 500+
                    cand_idx = [int(j) for j in np.argpartition(-row, k - 1)[:k].tolist()]
                cand_idx_per_atom.append(cand_idx)
                for j in cand_idx:
                    pairs.append((i, j))

            # (2) Run NLI in one batched (concurrent) call. Real LLMJudgeNLI
            # implements `score_many` with a ThreadPool; mocks fall back to serial.
            nli_inputs = [(atom_texts[i], cand_texts[j]) for i, j in pairs]
            if hasattr(self.nli, "score_many"):
                nli_scores = self.nli.score_many(nli_inputs)
            else:
                nli_scores = [self.nli.score(a, c) for a, c in nli_inputs]

            # (3) Fuse and select. JSD stays serial (mock is hash-O(1); real JSD
            # is Phase S2 and will batch via vLLM.)
            # selected: c_idx -> (best_fusion_score, dominant_signal)
            selected: dict[int, tuple[float, str]] = {}
            atom_logs: list[dict] = (
                [{"atom": atom_texts[i], "candidates": []} for i in range(len(atoms))]
                if self.debug_log is not None
                else []
            )
            for k_idx, (i, j) in enumerate(pairs):
                sigs = {
                    "sim": float(sim_mat[i, j]),
                    "nli": float(nli_scores[k_idx]),
                    "jsd": float(self.jsd.score(atom_texts[i], cand_texts[j])),
                }
                score, route = self.fusion.fuse(sigs)
                passed = score >= self.decision_threshold
                if passed and score > selected.get(j, (-1.0, ""))[0]:
                    # Dominant signal by raw value labels the cite's relation.
                    dom = max(sigs, key=lambda k: sigs[k])
                    selected[j] = (float(score), dom)
                if self.debug_log is not None:
                    atom_logs[i]["candidates"].append(
                        {
                            "c_idx": j,
                            "sim": sigs["sim"],
                            "nli": sigs["nli"],
                            "jsd": sigs["jsd"],
                            "fusion": float(score),
                            "route": route,
                            "passed": bool(passed),
                        }
                    )

            # Sort by fusion score descending; c_idx ascending for tie stability
            ordered = sorted(
                selected.keys(), key=lambda j: (-selected[j][0], j)
            )[: self.max_cites_per_statement]
            new_cites = [
                CitationSpan(
                    st_sent=int(sents[j]["c_idx"]),
                    ed_sent=int(sents[j]["c_idx"]),
                    start_char=int(sents[j]["start_idx"]),
                    end_char=int(sents[j]["end_idx"]),
                    cite=str(sents[j]["content"]),
                )
                for j in ordered
            ]
            out.append(Statement(statement=st.statement, citation=new_cites))
            # Record relation for each (st_idx, c_idx) we just selected; consumed
            # by `run()` when materializing `predicted_citations`.
            for j in ordered:
                _, dom_sig = selected[j]
                self._last_relations[(st_idx, int(sents[j]["c_idx"]))] = (
                    _SIG_TO_RELATION.get(dom_sig, "quotation")
                )

            if self.debug_log is not None:
                self.debug_log.append(
                    {
                        "stmt_idx": st_idx,
                        "stmt_text": st.statement,
                        "atoms": atom_texts,
                        "topk_per_atom": atom_logs,
                        "selected": [
                            {
                                "c_idx": j,
                                "score": selected[j][0],
                                "dominant_signal": selected[j][1],
                                "cite": cand_texts[j],
                            }
                            for j in ordered
                        ],
                    }
                )

        return out

    # ------------------------------------------------------------------
    # Sim-only refinement (BM25 / BGE baseline)
    # ------------------------------------------------------------------

    def _refine_sim_only(
        self, statements: list[Statement], sents: list[dict]
    ) -> list[Statement]:
        """For each statement, compute sim(stmt, candidate) for all candidates,
        take top-K by sim. No NLI, no decomposition. K = _DNA_MAX_CITES_PER_STATEMENT.

        Used by `mode="bm25"` / `mode="bge"` baselines on the paraphrase test set.
        """
        if not sents:
            return statements
        cand_texts = [s["content"] for s in sents]
        n_sent = len(cand_texts)
        if n_sent == 0:
            return statements

        stmt_texts = [st.statement for st in statements]
        sim_mat = self.sim.score_batch(stmt_texts, cand_texts)
        sim_mat = np.asarray(sim_mat, dtype=np.float32)

        out: list[Statement] = []
        for i, st in enumerate(statements):
            row = sim_mat[i]
            k = min(self.max_cites_per_statement, n_sent)
            # argpartition for O(n); then sort the K candidates by descending score
            top_idx = np.argpartition(-row, k - 1)[:k] if k < n_sent else np.arange(n_sent)
            ordered = sorted(top_idx.tolist(), key=lambda j: (-float(row[j]), int(j)))
            new_cites = [
                CitationSpan(
                    st_sent=int(sents[j]["c_idx"]),
                    ed_sent=int(sents[j]["c_idx"]),
                    start_char=int(sents[j]["start_idx"]),
                    end_char=int(sents[j]["end_idx"]),
                    cite=str(sents[j]["content"]),
                )
                for j in ordered
            ]
            out.append(Statement(statement=st.statement, citation=new_cites))
            # Sim-only modes have no signal mixture: every selected cite is a
            # surface-overlap hit, so it maps to "quotation".
            for j in ordered:
                self._last_relations[(i, int(sents[j]["c_idx"]))] = "quotation"

            if self.debug_log is not None:
                self.debug_log.append(
                    {
                        "stmt_idx": i,
                        "stmt_text": st.statement,
                        "selected": [
                            {"c_idx": j, "sim": float(row[j]), "cite": cand_texts[j]}
                            for j in ordered
                        ],
                    }
                )

        return out

    # ------------------------------------------------------------------
    # Listwise LLM refinement
    # ------------------------------------------------------------------

    def _refine_listwise(
        self, statements: list[Statement], sents: list[dict]
    ) -> list[Statement]:
        """Per statement: BGE pre-filter top-K → single listwise LLM call → parse.

        Instead of scoring each (atom, chunk) pair independently with NLI,
        present ALL top-K candidates to the LLM at once and ask it to select
        which ones support the statement. Contrastive reasoning in one call.
        """
        if not sents:
            return statements

        import json as _json
        import os
        import re

        import numpy as np
        from openai import OpenAI

        from src.telemetry.token_tracker import get_tracker

        api_key = os.environ.get("YUNWU_API_KEY") or os.environ.get("OPENAI_API_KEY")
        base_url = os.environ.get("YUNWU_BASE_URL")
        if not api_key:
            raise RuntimeError("YUNWU_API_KEY or OPENAI_API_KEY required for block_listwise")
        client = OpenAI(api_key=api_key, base_url=base_url)
        model = (
            os.environ.get("NLI_MODEL")
            or os.environ.get("JUDGE_MODEL")
            or "gpt-4o-mini"
        )

        cand_texts = [s["content"] for s in sents]
        n_sent = len(cand_texts)

        stmt_texts = [st.statement for st in statements]
        sim_mat = np.asarray(
            self.sim.score_batch(stmt_texts, cand_texts), dtype=np.float32
        )

        K = min(self.topk_per_atom, n_sent)

        out: list[Statement] = []
        for st_idx, st in enumerate(statements):
            statement_text = st.statement
            if not statement_text.strip():
                out.append(st)
                continue

            row = sim_mat[st_idx]
            if K < n_sent:
                top_indices = np.argpartition(-row, K - 1)[:K].tolist()
            else:
                top_indices = list(range(n_sent))
            top_indices = sorted(top_indices, key=lambda j: -float(row[j]))

            numbered_cands = "\n".join(
                f"[{rank}] {cand_texts[j][:500]}"
                for rank, j in enumerate(top_indices)
            )
            prompt = (
                f"Statement: {statement_text}\n\n"
                f"Candidate passages (numbered 0-{len(top_indices) - 1}):\n"
                f"{numbered_cands}\n\n"
                f"Which passages SUPPORT the statement above? "
                f'Return ONLY a JSON object: {{"supporting": [list of passage numbers]}}. '
                f"Only include passages that provide direct evidence for the statement. Be strict."
            )

            try:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=64,
                )
                get_tracker().record_response(model, resp)
                raw_text = resp.choices[0].message.content or ""
            except Exception:
                raw_text = ""

            selected_ranks: list[int] = []
            try:
                json_match = re.search(r"\{.*\}", raw_text, re.DOTALL)
                if json_match:
                    data = _json.loads(json_match.group(0))
                    selected_ranks = [int(x) for x in data.get("supporting", [])]
            except (ValueError, KeyError, TypeError):
                pass

            selected_j: list[int] = []
            for rank in selected_ranks:
                if 0 <= rank < len(top_indices):
                    selected_j.append(top_indices[rank])
            selected_j = selected_j[: self.max_cites_per_statement]

            new_cites = [
                CitationSpan(
                    st_sent=int(sents[j]["c_idx"]),
                    ed_sent=int(sents[j]["c_idx"]),
                    start_char=int(sents[j]["start_idx"]),
                    end_char=int(sents[j]["end_idx"]),
                    cite=str(sents[j]["content"]),
                )
                for j in selected_j
            ]
            out.append(Statement(statement=statement_text, citation=new_cites))

            for j in selected_j:
                self._last_relations[(st_idx, int(sents[j]["c_idx"]))] = "quotation"

        return out
