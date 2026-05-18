"""D&A mode wiring tests on the mock backend.

Verifies that mode="dna" decomposes statements, scores atoms × sentences,
and rewrites Statement.citation with valid CitationSpan objects pointing
back into the source context. mode="lac_s" is exercised side-by-side to
confirm the baseline path is untouched.
"""

import time

from src.attribution.pipeline import Pipeline
from src.attribution.signals.nli import LLMJudgeNLI
from src.data.schema import Chunk, CitationSpan, Doc, Sample, Statement


def _sample():
    # Two distinct chunks with different topics; the mock generator emits
    # one statement per chunk with `<cite>[i-i]</cite>` so postprocess yields
    # two statements pointing at different sentences of the joined context.
    return Sample(
        sample_id="s1",
        question="D&A 框架包含哪些组件？",
        docs=[
            Doc(
                doc_id="d1",
                chunks=[
                    Chunk(
                        chunk_id="d1-c0",
                        doc_id="d1",
                        text="D&A 框架包含原子事实分解 NLI Sim JSD 三个信号。",
                    ),
                    Chunk(
                        chunk_id="d1-c1",
                        doc_id="d1",
                        text="完全无关的填充段落讨论天气与饮食。",
                    ),
                ],
            )
        ],
    )


def test_dna_mode_runs_and_returns_statements():
    pipe = Pipeline(compute_backend="mock", mode="dna")
    pred = pipe.run(_sample())

    assert pred.statements, "D&A path must still emit statements"
    for st in pred.statements:
        assert isinstance(st, Statement)


def test_dna_mode_rewrites_citations_with_valid_spans():
    pipe = Pipeline(compute_backend="mock", mode="dna")
    pred = pipe.run(_sample())

    # At least one statement should pick up support from the source context.
    cited = [st for st in pred.statements if st.citation]
    assert cited, "expected D&A to attach at least one citation across statements"

    # CitationSpan invariants
    for st in cited:
        for c in st.citation:
            assert isinstance(c, CitationSpan)
            assert c.st_sent == c.ed_sent  # we cite single sentences
            assert c.start_char < c.end_char
            assert c.cite.strip() != ""


def test_dna_caps_citations_per_statement():
    pipe = Pipeline(compute_backend="mock", mode="dna")
    pred = pipe.run(_sample())
    for st in pred.statements:
        # Mirror postprocess.get_citations() cap of 3.
        assert len(st.citation) <= 3


def test_lac_s_mode_unchanged_by_dna_introduction():
    """mode='lac_s' (default) must still produce the official baseline output."""
    pred = Pipeline(compute_backend="mock", mode="lac_s").run(_sample())

    assert pred.prediction != ""
    assert "<statement>" in pred.prediction
    assert pred.statements
    # LAC-S citation count should NOT have been touched by the D&A path.
    # MockGenerator emits `<cite>[i-i]</cite>` per chunk → exactly 1 cite each.
    for st in pred.statements:
        assert len(st.citation) == 1


def test_dna_keeps_lac_s_cites_when_decomposer_returns_empty():
    """If decompose returns no atoms (e.g. statement too short), keep
    LAC-S citations rather than wiping them."""
    pipe = Pipeline(compute_backend="mock", mode="dna")

    # MockDecomposer returns [] for short / whitespace-only inputs (<5 chars).
    short_st = Statement(
        statement="hi",
        citation=[CitationSpan(st_sent=0, ed_sent=0, start_char=0, end_char=4, cite="abcd")],
    )
    out = pipe._refine_with_dna(
        [short_st],
        sents=[{"c_idx": 0, "content": "abcd", "start_idx": 0, "end_idx": 4}],
    )
    assert out[0].citation == short_st.citation


def test_dna_emits_empty_cite_when_no_candidate_passes_threshold():
    """When atoms decompose fine but no sentence crosses the fusion threshold,
    output an empty cite list. The judge's need_citation prompt handles
    transition statements; strapping in unrelated cites tanks precision."""
    pipe = Pipeline(compute_backend="mock", mode="dna", decision_threshold=0.99)

    # Atoms exist (statement long enough) but the threshold is unreachable.
    st = Statement(
        statement="量子隧穿是一种非经典的物理现象，使粒子穿越能垒。",
        citation=[CitationSpan(st_sent=0, ed_sent=0, start_char=0, end_char=4, cite="LACS")],
    )
    out = pipe._refine_with_dna(
        [st],
        sents=[
            {"c_idx": 0, "content": "今天天气很好", "start_idx": 0, "end_idx": 6},
            {"c_idx": 1, "content": "完全无关的句子", "start_idx": 6, "end_idx": 13},
        ],
    )
    assert out[0].citation == []  # empty, NOT the LAC-S fallback


def test_dna_orders_cites_by_fusion_score_not_c_idx():
    """The bug fix: cites must be ranked by descending fusion score, not
    by ascending sentence index. Otherwise context-front sentences win
    regardless of relevance (see plan L3.5 root-cause analysis).
    """
    pipe = Pipeline(compute_backend="mock", mode="dna", decision_threshold=0.0)

    # MockSim is Jaccard over chars + word tokens. Build sentences so that
    # c_idx=10 has high overlap with the atom, c_idx=0 has low overlap.
    # If sorting were by c_idx, c_idx=0 would come first.
    sents = [
        {"c_idx": i, "content": "noise filler 无关 段落 " + str(i), "start_idx": i * 20, "end_idx": (i + 1) * 20}
        for i in range(10)
    ]
    sents.append(
        {
            "c_idx": 10,
            "content": "原子事实分解 NLI Sim JSD 三信号融合是 D&A 框架的核心",
            "start_idx": 200,
            "end_idx": 230,
        }
    )

    st = Statement(
        statement="D&A 框架的核心是原子事实分解和三信号融合。",
        citation=[],
    )
    out = pipe._refine_with_dna([st], sents=sents)
    assert out[0].citation, "expected at least one cite to pass threshold"
    # Top-ranked cite must be c_idx=10 (high-overlap), not the c_idx=0 (low-overlap).
    assert out[0].citation[0].st_sent == 10


def test_dna_debug_log_records_per_atom_signals():
    """When debug_log is provided, each statement gets a trace entry with
    atoms, top-K candidates per atom, and the selected list."""
    log: list[dict] = []
    pipe = Pipeline(compute_backend="mock", mode="dna", debug_log=log)
    pipe.run(_sample())

    assert log, "debug_log should be populated when passed in"
    for entry in log:
        assert "stmt_idx" in entry
        assert "stmt_text" in entry
        assert "atoms" in entry
        assert "topk_per_atom" in entry
        assert "selected" in entry
        # Either atoms is empty (decomposer fallback) or each atom has candidates
        if entry["atoms"]:
            assert len(entry["topk_per_atom"]) == len(entry["atoms"])
            for ax in entry["topk_per_atom"]:
                assert "atom" in ax
                for c in ax["candidates"]:
                    for k in ("c_idx", "sim", "nli", "jsd", "fusion", "passed"):
                        assert k in c


def test_dna_mode_jsd_weight_is_zeroed():
    """Until real JSD lands (Phase S2), the DNA fusion weights must zero out
    the JSD contribution to avoid mock-noise pollution."""
    pipe = Pipeline(compute_backend="mock", mode="dna")
    w = pipe.fusion.weights
    assert w.balanced[2] == 0.0
    assert w.nli_dominant[2] == 0.0
    assert w.jsd_dominant[2] == 0.0


def test_lac_s_mode_keeps_default_fusion_weights():
    """lac_s mode does not touch fusion at all, so weights must stay default
    (third channel non-zero) to ease re-enable in Phase S2."""
    pipe = Pipeline(compute_backend="mock", mode="lac_s")
    w = pipe.fusion.weights
    assert w.jsd_dominant[2] > 0.0


def test_llm_judge_nli_score_many_preserves_order(monkeypatch):
    """Concurrent NLI must return verdicts in input order, not completion order.

    Inject artificial sleeps so an early input completes last; if order weren't
    preserved, the result list would shuffle. Also verifies max_workers > 1
    actually overlaps the calls (wall time < serial sum).
    """

    class _FakeMessage:
        def __init__(self, content):
            self.content = content

    class _FakeChoice:
        def __init__(self, content):
            self.message = _FakeMessage(content)

    class _FakeResp:
        def __init__(self, content):
            self.choices = [_FakeChoice(content)]
            self.usage = None

    class _FakeChat:
        def __init__(self):
            self.completions = self

        def create(self, *, model, messages, **kw):
            user = messages[0]["content"]
            # Delay first/second pair more than the third so completion order
            # differs from submission order.
            if "atom_a" in user:
                time.sleep(0.30)
                return _FakeResp("entail")
            if "atom_b" in user:
                time.sleep(0.20)
                return _FakeResp("contradict")
            time.sleep(0.05)
            return _FakeResp("neutral")

    class _FakeClient:
        def __init__(self):
            self.chat = _FakeChat()

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    nli = LLMJudgeNLI(max_workers=4)
    nli._client = _FakeClient()  # bypass _get_client OpenAI import

    pairs = [
        ("atom_a", "ctx"),
        ("atom_b", "ctx"),
        ("atom_c", "ctx"),
    ]
    # Warm up: first call pays Python import-lock cost under concurrent load
    # (~700ms on Windows for first ThreadPoolExecutor + lazy imports).
    nli.score_many(pairs)

    t0 = time.time()
    out = nli.score_many(pairs)
    elapsed = time.time() - t0

    assert out == [1.0, 0.0, 0.5], f"order mismatch: {out}"
    # Serial would be ~0.55s; concurrent must be < 0.45s with max_workers=4
    # (largest single sleep 0.30s + thread overhead).
    assert elapsed < 0.45, f"score_many not actually concurrent (elapsed={elapsed:.3f}s)"


def test_llm_judge_nli_score_many_empty_and_singleton():
    """Empty / singleton inputs must short-circuit without spinning up threads."""
    nli = LLMJudgeNLI(max_workers=4)
    assert nli.score_many([]) == []

    # Singleton goes through self.score → would hit network; just verify the
    # short-circuit path returns synchronously by stubbing _score_one.
    calls: list = []

    def _stub(client, atom, chunk):
        calls.append((atom, chunk))
        return 0.7

    nli._client = object()
    nli._score_one = _stub  # type: ignore[assignment]
    out = nli.score_many([("a", "c")])
    assert out == [0.7]
    assert calls == [("a", "c")]
