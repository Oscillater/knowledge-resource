"""Gradio demo: end-to-end attribution with per-atom red/yellow/green highlighting.

Hover any colored span to see the top-3 supporting chunks and per-signal scores.
The atom-vs-chunk score matrix is collapsible at the bottom for power-user inspection.

Color tiers (per atom × best chunk):
  * **red**    — NLI < 0.15  (model believes the chunk *contradicts* the claim)
  * **green**  — fused ≥ 0.6 (strong support)
  * **yellow** — fused ≥ 0.3 (weak support)
  * **gray**   — otherwise   (unsupported)

Two run modes:
  * **Replay**: reads pre-computed real-pipeline results from `src/demo/cache/`.
    Instant (< 0.5s), no API key needed; only works for the preset Examples.
  * **Live**: calls real backend (api, needs `YUNWU_API_KEY` or `OPENAI_API_KEY`).
    Runs the actual pipeline; 5-15s. Can take docs from the textbox or from an
    uploaded Sample JSONL file.

Run:
    uv run python -m src.demo.gradio_app
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Literal

from src.attribution.fusion import DynamicFusion
from src.attribution.pipeline import Backend, Mode, Pipeline
from src.data.schema import Chunk, Doc, Prediction, Sample

# -------- paths ------------------------------------------------------------

_CACHE_DIR = Path(__file__).parent / "cache"
_SAMPLES_DIR = _CACHE_DIR / "samples"

# -------- defaults (for backward-compat / initial textbox values) ----------

_FALLBACK_QUESTION = (
    "What signals does the D&A framework use to attribute citations, "
    "and which one turned out to be empirically dead?"
)

_FALLBACK_DOCS_TEXT = (
    "doc1\tThe D&A framework decomposes a generated answer into atomic facts and attributes each fact back to a retrieved chunk.\n"
    "doc1\tThree signals are combined: BGE semantic similarity, NLI entailment, and ARC-JSD mechanistic divergence.\n"
    "doc1\tA dynamic-weight router picks per-atom which signal regime dominates.\n"
    "doc2\tWe ran a 44-cell grid search over the JSD weight on LongBench-Chat.\n"
    "doc2\tAcross every cell the optimum is w_jsd = 0; adding JSD never moved fused F1 by more than the judge variance.\n"
    "doc2\tThis matches the negative finding reported in HE-eval 2510.02629 for gradient-attribution methods at long context.\n"
    "doc3\tBlock-grain candidates (sliding window of 10 sentences, overlap 3) lift F1 from 0.28 to 0.41 on LongBench-Chat.\n"
    "doc3\tThis is the dominant lever in our pipeline, not signal fusion.\n"
    "doc4\tThe lexical BM25 baseline scores 0.35 on the same set, well below the block_dna configuration.\n"
)


def _load_demo_samples() -> list[dict]:
    """Load demo sample fixtures from src/demo/cache/samples/*.json.

    Each file: {sample_id, demo_label, title, question, docs_text, answer}
    """
    if not _SAMPLES_DIR.exists():
        return []
    out = []
    for fp in sorted(_SAMPLES_DIR.glob("*.json")):
        try:
            out.append(json.loads(fp.read_text(encoding="utf-8")))
        except Exception:
            continue
    return out


_DEMO_SAMPLES = _load_demo_samples()


# Default to the first real LBC demo sample so ▶ Replay works out of the box;
# fall back to the synthetic self-referential snippet only if no cache exists.
if _DEMO_SAMPLES:
    _DEFAULT_QUESTION = _DEMO_SAMPLES[0]["question"]
    _DEFAULT_DOCS_TEXT = _DEMO_SAMPLES[0]["docs_text"]
    _DEFAULT_MODE = "block_dna"  # rich hover with sim/nli/jsd matrix
else:
    _DEFAULT_QUESTION = _FALLBACK_QUESTION
    _DEFAULT_DOCS_TEXT = _FALLBACK_DOCS_TEXT
    _DEFAULT_MODE = "dna"


# Strip inline `[chunk_id]` markers before decomposing — these are useful for
# real-LLM outputs (the marker IS the citation) but they pollute MockDecomposer
# which would otherwise produce "...evidence[d1-c0]" as an "atom".
_CITE_MARKER = re.compile(r"\[[^\[\]\s]+?\]")


def _parse_docs(text: str) -> list[Doc]:
    """Parse `doc_id<TAB>chunk_text` per line into a docs list."""
    by_doc: dict[str, list[Chunk]] = {}
    for line in text.splitlines():
        if "\t" not in line:
            continue
        doc_id, body = line.split("\t", 1)
        doc_id = doc_id.strip()
        body = body.strip()
        if not doc_id or not body:
            continue
        chunks = by_doc.setdefault(doc_id, [])
        chunks.append(Chunk(chunk_id=f"{doc_id}-c{len(chunks)}", doc_id=doc_id, text=body))
    return [Doc(doc_id=d, title=d, chunks=cs) for d, cs in by_doc.items()]


def _docs_text_from_sample(sample_data: dict) -> str:
    """Already prepared in the JSON's docs_text field."""
    return sample_data["docs_text"]


def _input_key(question: str, docs_text: str) -> str:
    h = hashlib.sha1()
    h.update(question.strip().encode("utf-8"))
    h.update(b"\x00")
    h.update(docs_text.strip().encode("utf-8"))
    return h.hexdigest()[:16]


def _resolve_demo_label(question: str, docs_text: str) -> str | None:
    """If (question, docs_text) matches one of the demo samples, return its
    demo_label (used for cache lookup); else None."""
    key = _input_key(question, docs_text)
    for s in _DEMO_SAMPLES:
        if _input_key(s["question"], s["docs_text"]) == key:
            return s["demo_label"]
    return None


_RED = "#ffb3b3"      # contradiction
_GREEN = "#bff5bf"    # strong support
_YELLOW = "#fff3a8"   # weak support
_GRAY = "#e5e5e5"     # unsupported


def _color(fused: float, nli: float | None = None) -> str:
    if nli is not None and nli < 0.15:
        return _RED
    if fused >= 0.6:
        return _GREEN
    if fused >= 0.3:
        return _YELLOW
    return _GRAY


def _css() -> str:
    return """
    <style>
      .atom { padding:3px 6px; margin:3px 2px; border-radius:4px;
              display:inline-block; cursor:help; border:1px solid #00000010;
              white-space: pre-wrap; }
      .atom:hover { box-shadow: 0 0 0 2px #4a90e2; }
      .legend span { padding:2px 8px; border-radius:3px; margin-right:6px;
                     border:1px solid #00000010; }
      .meta { color:#666; font-size:90%; }
      details { margin-top: 14px; }
      details summary { cursor:pointer; color:#4a90e2; }
      table.dbg { border-collapse:collapse; font-size:90%; margin-top:6px; }
      table.dbg th, table.dbg td { border:1px solid #ccc; padding:3px 8px; }
    </style>
    """


def _flatten_docs_for_pipeline(sample: Sample) -> Sample:
    """Pipeline's api backend reads `sample.docs[0].text` as the full context
    (LongBench-Cite one-shot convention). Demo input via `_parse_docs` only
    populates `chunks`, and multi-doc demos have several `Doc` entries — both
    break the api path. Collapse into a single Doc whose `text` is the joined
    chunk content of all docs, preserving per-chunk metadata."""
    if not sample.docs:
        return sample
    flat_chunks = [c for d in sample.docs for c in d.chunks]
    joined_text = "\n".join(c.text for c in flat_chunks)
    new_doc = Doc(
        doc_id=sample.docs[0].doc_id if sample.docs else "demo",
        title=sample.docs[0].title or "demo",
        text=joined_text,
        chunks=flat_chunks,
    )
    return Sample(
        sample_id=sample.sample_id,
        question=sample.question,
        docs=[new_doc],
        answer=sample.answer,
        meta=sample.meta,
    )


def _render_live(
    sample: Sample,
    backend: Backend,
    mode: Mode = "dna",
) -> tuple[str, Prediction]:
    """Compute signals live and render HTML + Prediction.

    For sim-only modes (bm25 / bge / lac_s / post_lcs / block_listwise) we just
    show the pipeline's statement+cite output — these modes don't compute NLI
    so the per-atom signal matrix would be all-zero / wasted API calls.
    For dna / block_dna we keep the rich atom × chunk hover view since they
    naturally compute sim+nli+jsd per pair.
    """
    pipe = Pipeline(compute_backend=backend, mode=mode)
    sample = _flatten_docs_for_pipeline(sample)
    pred = pipe.run(sample)

    rich_modes = ("dna", "block_dna")
    if mode in rich_modes:
        pipe.retriever.index(sample.docs)
        chunks = pipe.retriever.retrieve(sample.question, k=pipe.top_k)
        raw_answer = sample.answer or pipe.generator.generate(sample.question, chunks)
        clean_answer = _CITE_MARKER.sub("", raw_answer).strip()
        atoms = pipe.decomposer.decompose(clean_answer)
        fusion: DynamicFusion = pipe.fusion

        out: list[str] = [
            _css(),
            f"<p class='meta'>Backend: <code>{backend}</code> · mode: <code>{mode}</code> · "
            f"retrieved {len(chunks)} chunks · {len(atoms)} atomic facts</p>",
            _legend_html(),
            "<h4>Generated answer</h4>",
            "<div style='line-height:2.2'>",
        ]
        debug_rows: list[str] = []

        for atom in atoms:
            per_chunk: list[tuple[float, str, dict[str, float]]] = []
            for c in chunks:
                sigs = {
                    "sim": float(pipe.sim.score(atom.text, c.text)),
                    "nli": float(pipe.nli.score(atom.text, c.text)),
                    "jsd": float(pipe.jsd.score(atom.text, c.text)),
                }
                score, route = fusion.fuse(sigs)
                per_chunk.append((score, route, sigs))
            out.append(_atom_span(atom.text, chunks, per_chunk))
            debug_rows.append(_atom_dbg_row(atom.text, per_chunk))

        out.append("</div>")
        if raw_answer != clean_answer:
            out.append(
                "<details><summary>Show raw generator output (with original [citation] markers)</summary>"
                f"<pre style='white-space:pre-wrap'>{html.escape(raw_answer)}</pre></details>"
            )
        if debug_rows and chunks:
            out.append(_debug_table(chunks, debug_rows))
        return "\n".join(out), pred

    # Sim-only / listwise modes: just show statement + cited evidence snippets.
    out = [
        _css(),
        f"<p class='meta'>Backend: <code>{backend}</code> · mode: <code>{mode}</code> · "
        f"{len(pred.statements)} statements · {len(pred.predicted_citations)} citation groups</p>",
        "<h4>Statements &amp; cited evidence</h4>",
        "<div style='line-height:1.6'>",
    ]
    for i, st in enumerate(pred.statements, 1):
        out.append(
            "<div style='margin:0.6em 0;padding:0.5em 0.7em;"
            "border-left:3px solid #4a90e2;background:#f7faff;'>"
            f"<div><b>S{i}.</b> {html.escape(st.statement)}</div>"
        )
        cites = [c for c in (st.citation or []) if c and c.cite]
        if cites:
            out.append("<ul style='margin:0.4em 0 0 1.2em;padding:0;'>")
            for c in cites:
                snippet = html.escape(c.cite.strip())
                if len(snippet) > 280:
                    snippet = snippet[:280] + "…"
                out.append(
                    f"<li style='color:#444;font-size:0.9em;'>"
                    f"<span style='color:#888;'>cite&nbsp;</span>{snippet}</li>"
                )
            out.append("</ul>")
        else:
            out.append(
                "<div style='color:#a00;font-size:0.9em;margin-top:0.3em;'>"
                "(no citation produced for this statement)</div>"
            )
        out.append("</div>")
    out.append("</div>")
    out.append(
        f"<p class='meta'><code>{mode}</code> 是单信号 / listwise 方法，不计算 atom 级 "
        "sim+NLI+JSD 矩阵；要看完整三信号 hover 切到 <code>block_dna</code>。</p>"
    )
    return "\n".join(out), pred


def _atom_span(atom_text: str, chunks: list[Chunk],
               per_chunk: list[tuple[float, str, dict[str, float]]]) -> str:
    """Single colored span with hover tooltip showing top-3 supporting chunks."""
    if not per_chunk:
        return f"<span class='atom' style='background:{_GRAY}'>{html.escape(atom_text)}</span>"
    order = sorted(range(len(per_chunk)), key=lambda i: -per_chunk[i][0])
    best_score = per_chunk[order[0]][0]
    best_nli = per_chunk[order[0]][2].get("nli")
    bg = _color(best_score, best_nli)
    tip_lines = [f"Best fused = {best_score:.2f}"]
    for i in order[:3]:
        s, route, sigs = per_chunk[i]
        c = chunks[i]
        tip_lines.append(
            f"[{c.chunk_id}] fused={s:.2f} ({route})"
            f"  sim={sigs.get('sim', 0):.2f} nli={sigs.get('nli', 0):.2f} jsd={sigs.get('jsd', 0):.2f}"
            f"\n    {c.text}"
        )
    tip = html.escape("\n".join(tip_lines), quote=True)
    return (
        f"<span class='atom' style='background:{bg}' title=\"{tip}\">"
        f"{html.escape(atom_text)}</span>"
    )


def _atom_dbg_row(atom_text: str,
                  per_chunk: list[tuple[float, str, dict[str, float]]]) -> str:
    cells = "".join(
        f"<td style='background:{_color(s, sigs.get('nli'))};text-align:center'>"
        f"{s:.2f}<br>"
        f"<span class='meta'>{sigs.get('sim',0):.2f}/{sigs.get('nli',0):.2f}/{sigs.get('jsd',0):.2f}</span>"
        "</td>"
        for s, _, sigs in per_chunk
    )
    return (
        f"<tr><th style='text-align:left;max-width:280px'>"
        f"{html.escape(atom_text)}</th>{cells}</tr>"
    )


def _debug_table(chunks: list[Chunk], rows: list[str]) -> str:
    header_cells = "".join(
        f"<th><code>{html.escape(c.chunk_id)}</code><br>"
        f"<span class='meta'>{html.escape(c.text[:20])}…</span></th>"
        for c in chunks
    )
    return (
        "<details><summary>Show full atom × chunk score matrix "
        "(cell = fused; sub = sim/nli/jsd)</summary>"
        f"<table class='dbg'><tr><th></th>{header_cells}</tr>"
        + "".join(rows)
        + "</table></details>"
    )


def _legend_html() -> str:
    return (
        "<p class='legend'>"
        f"<span style='background:{_GREEN}'>strong (fused ≥ 0.6)</span>"
        f"<span style='background:{_YELLOW}'>weak (fused ≥ 0.3)</span>"
        f"<span style='background:{_GRAY}'>unsupported (&lt; 0.3)</span>"
        f"<span style='background:{_RED}'>contradicted (NLI &lt; 0.15)</span>"
        "<span class='meta'>↑ hover any atom for evidence</span>"
        "</p>"
    )


def _wrap_downloadable(html_body: str, pred: Prediction) -> tuple[str, str, str]:
    """Return (inline_html_for_panel, html_file_path, json_file_path)."""
    full = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>D&A Attribution Demo Output</title></head>"
        f"<body style='font-family:system-ui,sans-serif;padding:20px;max-width:900px;margin:auto'>"
        f"{html_body}"
        "</body></html>"
    )
    tmp_dir = Path(tempfile.gettempdir()) / "dna_demo"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time() * 1000)
    html_path = tmp_dir / f"attribution_{ts}.html"
    json_path = tmp_dir / f"prediction_{ts}.json"
    html_path.write_text(full, encoding="utf-8")
    json_path.write_text(pred.model_dump_json(indent=2), encoding="utf-8")
    return html_body, str(html_path), str(json_path)


def _load_cache(demo_label: str, mode: str) -> tuple[str, Prediction] | None:
    fp = _CACHE_DIR / f"{demo_label}_{mode}.json"
    if not fp.exists():
        return None
    try:
        data = json.loads(fp.read_text(encoding="utf-8"))
        pred = Prediction.model_validate(data["prediction"])
        return data["html"], pred
    except Exception:
        return None


def _missing_cache_msg(label: str | None, mode: str) -> str:
    if label is None:
        return (
            "<p style='color:#a00'><b>未找到缓存：</b>当前 query/docs 不属于预填 Examples 列表。</p>"
            "<p class='meta'>请：(1) 点击下方任一 Example 加载预制样本，或 (2) 点 \"调用真实后端\" 按钮实时跑。</p>"
        )
    return (
        f"<p style='color:#a00'><b>未找到缓存：</b>样本 <code>{label}</code> 在 <code>{mode}</code> 模式下未预录。</p>"
        "<p class='meta'>该 (sample, mode) 组合的缓存尚未生成；请改用 \"调用真实后端\" 或换一个 mode。</p>"
    )


def _run_replay(question: str, docs_text: str, mode: str) -> tuple[str, str | None, str | None]:
    label = _resolve_demo_label(question, docs_text)
    if label is None:
        return _missing_cache_msg(None, mode), None, None
    cached = _load_cache(label, mode)
    if cached is None:
        return _missing_cache_msg(label, mode), None, None
    html_body, pred = cached
    return _wrap_downloadable(html_body, pred)


def _parse_uploaded_sample(file_path: str | None) -> Sample | None:
    """Read a Sample JSONL (single line) and validate. Returns None if invalid."""
    if not file_path:
        return None
    try:
        p = Path(file_path)
        # Support both JSON (single Sample) and JSONL (first record)
        text = p.read_text(encoding="utf-8").strip()
        if not text:
            return None
        first_line = text.split("\n", 1)[0]
        data = json.loads(first_line)
        return Sample.model_validate(data)
    except Exception:
        return None


_LIVE_ENV_VARS = [
    ("YUNWU_API_KEY", "API key", "sk-...（OpenAI 兼容端点）", "", True),
    ("YUNWU_BASE_URL", "Base URL", "https://yunwu.ai/v1", "https://yunwu.ai/v1", False),
    ("QWEN_API_MODEL", "Generator model", "qwen2.5-7b-instruct", "", False),
    ("DECOMPOSE_MODEL", "Decompose model（dna / block_dna 用）", "deepseek-chat", "", False),
    ("NLI_MODEL", "NLI model（dna / block_dna 用；留空则下载本地 DeBERTa-v3 ≈280MB）", "gpt-4o-mini", "", False),
    ("HF_ENDPOINT", "HuggingFace 镜像", "https://hf-mirror.com", "", False),
]


def _run_live(question: str, docs_text: str, mode: str,
              uploaded_file: str | None,
              *env_overrides: str) -> tuple[str, str | None, str | None]:
    """Live handler: call the real pipeline end-to-end.

    `env_overrides` is positional, in the order of `_LIVE_ENV_VARS`. Each non-
    empty value temporarily overrides the corresponding env var for this call.
    If `uploaded_file` parses as a valid Sample JSONL, it replaces the textbox.
    """
    sample = _parse_uploaded_sample(uploaded_file)
    if sample is None:
        sample = Sample(sample_id="demo", question=question, docs=_parse_docs(docs_text))

    saved: dict[str, str | None] = {}
    for (name, _, _, _, _), value in zip(_LIVE_ENV_VARS, env_overrides):
        if value and value.strip():
            saved[name] = os.environ.get(name)
            os.environ[name] = value.strip()

    try:
        body, pred = _render_live(sample, "api", mode=mode)  # type: ignore[arg-type]
    except NotImplementedError as e:
        return f"<p style='color:#a00'><b>Backend 不可用：</b> {html.escape(str(e))}</p>", None, None
    except RuntimeError as e:
        msg = (
            f"<p style='color:#a00'><b>Runtime 错误：</b> {html.escape(str(e))}</p>"
            "<p class='meta'>检查左侧 API key / Base URL / model 名是否填对。"
            "也可以启动前 <code>export YUNWU_API_KEY=sk-...</code> 等环境变量。</p>"
        )
        return msg, None, None
    except Exception as e:  # pragma: no cover
        return f"<p style='color:#a00'><b>错误：</b> {html.escape(repr(e))}</p>", None, None
    finally:
        for name, old in saved.items():
            if old is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = old
    return _wrap_downloadable(body, pred)


def _build_examples() -> list[list[str]]:
    """[[question, docs_text, mode], ...] for gr.Examples.

    Real LBC samples first (cache-backed → 缓存模式 work); synthetic fallback
    last with mode=bm25 so 实时推理 测试时只触发 1 个 generator call。
    """
    out: list[list[str]] = []
    for s in _DEMO_SAMPLES:
        out.append([s["question"], s["docs_text"], "block_dna"])
    out.append([_FALLBACK_QUESTION, _FALLBACK_DOCS_TEXT, "bm25"])
    return out


_ALL_MODES = ["dna", "block_dna", "lac_s", "post_lcs", "bm25", "bge", "block_listwise"]


def _cached_modes_for(question: str, docs_text: str) -> list[str]:
    """Return the list of modes whose cache exists for this (question, docs) pair.

    Empty list if (question, docs) doesn't match any known demo sample.
    """
    label = _resolve_demo_label(question, docs_text)
    if not label:
        return []
    prefix = f"{label}_"
    modes: list[str] = []
    for p in sorted(_CACHE_DIR.glob(f"{label}_*.json")):
        if p.stem.startswith(prefix):
            modes.append(p.stem[len(prefix):])
    return modes


def _resolve_modes_for_backend(question: str, docs_text: str, backend: str) -> list[str]:
    if backend == "live":
        return _ALL_MODES
    return _cached_modes_for(question, docs_text)


def build_demo():
    import gradio as gr

    examples = _build_examples()
    initial_modes = _resolve_modes_for_backend(_DEFAULT_QUESTION, _DEFAULT_DOCS_TEXT, "replay")
    initial_mode = _DEFAULT_MODE if _DEFAULT_MODE in initial_modes else (initial_modes[0] if initial_modes else _DEFAULT_MODE)

    with gr.Blocks(title="D&A Attribution Demo") as demo:
        gr.Markdown(
            "## D&A 细粒度溯源 demo\n"
            "把模型回答拆成原子事实，再用 BM25 / BGE / NLI / JSD 多信号融合，"
            "把每个原子配到最相关的源句。彩色 span 表示「该原子的最佳匹配 chunk」，"
            "hover 上去看 top-3 候选与三信号分数。\n\n"
            "顶部切「缓存」直接读已跑好的结果（毫秒级，只对预填样本有效，下拉里只列有缓存的 mode）；"
            "切「实时推理」会真跑一次 pipeline，依赖右下方填写的 API key + 模型名等。"
        )
        with gr.Row():
            with gr.Column(scale=1):
                backend = gr.Radio(
                    choices=[("缓存（毫秒级）", "replay"), ("实时推理（跑 pipeline）", "live")],
                    value="replay",
                    label="后端",
                )
                q = gr.Textbox(value=_DEFAULT_QUESTION, label="Question", lines=2)
                d = gr.Textbox(
                    value=_DEFAULT_DOCS_TEXT,
                    label="Docs（每行：`doc_id<TAB>句子`）",
                    lines=12,
                )
                m = gr.Dropdown(
                    choices=initial_modes if initial_modes else _ALL_MODES,
                    value=initial_mode,
                    label="Mode",
                )

                # --- live-only config: 6 env-var boxes ---
                live_boxes: list[gr.Textbox] = []
                with gr.Group(visible=False) as live_config:
                    gr.Markdown("**实时推理依赖的环境变量**（留空则用 env 当前值或代码默认）")
                    for name, label, default_hint, prefill, is_secret in _LIVE_ENV_VARS:
                        cur = os.environ.get(name, "")
                        tb = gr.Textbox(
                            value=prefill if not cur else "",
                            type="password" if is_secret else "text",
                            label=f"{label}  ·  ${name}",
                            placeholder=(f"env 已设：{('***' if is_secret else cur)}"
                                         if cur else f"默认：{default_hint}"),
                            lines=1,
                        )
                        live_boxes.append(tb)
                    up = gr.File(
                        label="(可选) 上传 Sample JSONL 覆盖文本框",
                        file_types=[".jsonl", ".json"],
                    )

                run_btn = gr.Button("运行", variant="primary")
                gr.Examples(
                    examples=examples,
                    inputs=[q, d, m],
                    label="预填样本（点一行加载到上方）",
                )
            with gr.Column(scale=2):
                out_html = gr.HTML()
                gr.Markdown(
                    "<small class='meta'>JSON = pipeline 决策结果（statement → cite）；"
                    "HTML = 含三信号分数的 atom 级探测视图，可单独打开。</small>"
                )
                out_html_file = gr.File(label="Download standalone HTML", interactive=False)
                out_json_file = gr.File(label="Download Prediction JSON", interactive=False)

        # --- reactive mode dropdown + visibility on backend change / q+d change ---

        def _refresh_mode(question: str, docs_text: str, backend_val: str, current_mode: str):
            modes = _resolve_modes_for_backend(question, docs_text, backend_val)
            if not modes:
                return gr.update(choices=[], value=None,
                                 label="Mode (此输入无缓存；切实时推理或换样本)")
            value = current_mode if current_mode in modes else modes[0]
            return gr.update(choices=modes, value=value, label="Mode")

        def _refresh_live_widgets(backend_val: str):
            return gr.update(visible=backend_val == "live")

        backend.change(_refresh_mode, [q, d, backend, m], m)
        backend.change(_refresh_live_widgets, backend, live_config)
        # Only refresh when textbox loses focus (typing each char would re-glob cache dir).
        q.blur(_refresh_mode, [q, d, backend, m], m)
        d.blur(_refresh_mode, [q, d, backend, m], m)

        # --- single run handler dispatches by backend ---

        def _run(question: str, docs_text: str, mode: str, backend_val: str,
                 uploaded: str | None, *live_values: str):
            if backend_val == "live":
                return _run_live(question, docs_text, mode, uploaded, *live_values)
            return _run_replay(question, docs_text, mode)

        run_btn.click(
            _run,
            [q, d, m, backend, up, *live_boxes],
            [out_html, out_html_file, out_json_file],
        )
    return demo


if __name__ == "__main__":  # pragma: no cover
    build_demo().launch(server_name="127.0.0.1")
