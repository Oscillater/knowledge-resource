"""Gradio demo: end-to-end attribution with per-atom highlighting + hover.

Default backend = "mock" (no GPU, no API keys). Switch via the dropdown to
"api" once env keys are set, or "local_gpu" once Phase S is online.

Run:
    uv run python -m src.demo.gradio_app
"""

from __future__ import annotations

import html
import re

from src.attribution.fusion import DynamicFusion
from src.attribution.pipeline import Backend, Pipeline
from src.data.schema import Chunk, Doc, Sample

_DEFAULT_DOCS_TEXT = (
    "doc1\t原子事实分解通过将回答拆为最小命题来定位证据。\n"
    "doc1\t句子级引用粒度太粗，无法处理压缩改写。\n"
    "doc2\t三信号融合包含语义相似度、自然语言推理和 JSD 散度。\n"
    "doc2\t动态权重根据信号置信度自适应调节。\n"
    "doc3\tBM25 仍然是稳健的稀疏检索基线。\n"
)
_DEFAULT_QUESTION = "D&A 框架如何处理改写鲁棒的细粒度溯源？"

# Strip inline `[chunk_id]` markers before decomposing — these are useful for
# real-LLM outputs (the marker IS the citation) but they pollute MockDecomposer
# which would otherwise produce "...证据[d1-c0]" as an "atom".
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


def _color(score: float) -> str:
    if score >= 0.6:
        return "#bff5bf"  # green — strong support
    if score >= 0.3:
        return "#fff3a8"  # yellow — weak support
    return "#e5e5e5"      # gray — unsupported


def _render(sample: Sample, backend: Backend) -> str:
    """Render: each atom = one colored span; hover shows top chunks + signals."""
    pipe = Pipeline(compute_backend=backend)
    pipe.retriever.index(sample.docs)
    chunks = pipe.retriever.retrieve(sample.question, k=pipe.top_k)
    raw_answer = sample.answer or pipe.generator.generate(sample.question, chunks)
    # Strip [chunk_id] markers so the decomposer sees clean prose.
    clean_answer = _CITE_MARKER.sub("", raw_answer).strip()
    atoms = pipe.decomposer.decompose(clean_answer)
    fusion: DynamicFusion = pipe.fusion

    css = """
    <style>
      .atom { padding:3px 6px; margin:3px 2px; border-radius:4px;
              display:inline-block; cursor:help; border:1px solid #00000010; }
      .atom:hover { box-shadow: 0 0 0 2px #4a90e2; }
      .legend span { padding:2px 8px; border-radius:3px; margin-right:6px; }
      .meta { color:#666; font-size:90%; }
      details { margin-top: 14px; }
      details summary { cursor:pointer; color:#4a90e2; }
      table.dbg { border-collapse:collapse; font-size:90%; margin-top:6px; }
      table.dbg th, table.dbg td { border:1px solid #ccc; padding:3px 8px; }
    </style>
    """

    out: list[str] = [
        css,
        f"<p class='meta'>Backend: <code>{backend}</code> · "
        f"retrieved {len(chunks)} chunks · {len(atoms)} atomic facts</p>",
        "<p class='legend'>"
        "<span style='background:#bff5bf'>strong (≥0.6)</span>"
        "<span style='background:#fff3a8'>weak (≥0.3)</span>"
        "<span style='background:#e5e5e5'>unsupported (&lt;0.3)</span>"
        "<span class='meta'>↑ hover any atom for evidence</span>"
        "</p>",
        "<h4>Generated answer</h4>",
        "<div style='line-height:2.2'>",
    ]

    debug_rows: list[str] = []  # collapsible full matrix at the bottom

    for atom in atoms:
        # Score this atom against every retrieved chunk (preserve chunk order
        # so that the debug matrix below lines up with its header).
        per_chunk: list[tuple[float, str, dict[str, float]]] = []  # aligned with `chunks`
        for c in chunks:
            sigs = {
                "sim": float(pipe.sim.score(atom.text, c.text)),
                "nli": float(pipe.nli.score(atom.text, c.text)),
                "jsd": float(pipe.jsd.score(atom.text, c.text)),
            }
            score, route = fusion.fuse(sigs)
            per_chunk.append((score, route, sigs))

        # Top-k by score for the hover tooltip + the color of the atom.
        order = sorted(range(len(chunks)), key=lambda i: -per_chunk[i][0])
        best_score = per_chunk[order[0]][0] if order else 0.0
        bg = _color(best_score)

        tip_lines = [f"Best fused = {best_score:.2f}"]
        for i in order[:3]:
            s, route, sigs = per_chunk[i]
            c = chunks[i]
            tip_lines.append(
                f"[{c.chunk_id}] fused={s:.2f} ({route})"
                f"  sim={sigs['sim']:.2f} nli={sigs['nli']:.2f} jsd={sigs['jsd']:.2f}"
                f"\n    {c.text}"
            )
        tip = html.escape("\n".join(tip_lines), quote=True)

        out.append(
            f"<span class='atom' style='background:{bg}' title=\"{tip}\">"
            f"{html.escape(atom.text)}</span>"
        )

        # Debug matrix row — cells in CHUNK order to match the header.
        cells = "".join(
            f"<td style='background:{_color(s)};text-align:center'>{s:.2f}<br>"
            f"<span class='meta'>{sigs['sim']:.2f}/{sigs['nli']:.2f}/{sigs['jsd']:.2f}</span></td>"
            for s, _, sigs in per_chunk
        )
        debug_rows.append(
            f"<tr><th style='text-align:left;max-width:280px'>"
            f"{html.escape(atom.text)}</th>{cells}</tr>"
        )

    out.append("</div>")

    # Optional: show the cleaned answer separately so the user sees what was
    # actually decomposed (useful when the LLM produced markers).
    if raw_answer != clean_answer:
        out.append(
            "<details><summary>Show raw answer (with original [citation] markers)</summary>"
            f"<pre style='white-space:pre-wrap'>{html.escape(raw_answer)}</pre></details>"
        )

    # Full atom × chunk matrix for power users.
    if debug_rows and chunks:
        header_cells = "".join(
            f"<th><code>{html.escape(c.chunk_id)}</code><br>"
            f"<span class='meta'>{html.escape(c.text[:20])}…</span></th>"
            for c in chunks
        )
        out.append(
            "<details><summary>Show full atom × chunk score matrix "
            "(cell = fused, sub = sim/nli/jsd)</summary>"
            f"<table class='dbg'><tr><th></th>{header_cells}</tr>"
            + "".join(debug_rows)
            + "</table></details>"
        )

    return "\n".join(out)


def _run(question: str, docs_text: str, backend: str) -> str:
    sample = Sample(sample_id="demo", question=question, docs=_parse_docs(docs_text))
    try:
        return _render(sample, backend)  # type: ignore[arg-type]
    except NotImplementedError as e:
        return f"<p style='color:#a00'><b>Backend unavailable:</b> {html.escape(str(e))}</p>"
    except Exception as e:  # pragma: no cover
        return f"<p style='color:#a00'><b>Error:</b> {html.escape(repr(e))}</p>"


def build_demo():
    import gradio as gr

    with gr.Blocks(title="D&A Attribution Demo") as demo:
        gr.Markdown(
            "# D&A 细粒度溯源 Demo (Phase L — Mock)\n"
            "Each atomic fact is colored by its best-matching chunk. "
            "**Hover any colored span** to see the top-3 supporting chunks and signal scores."
        )
        with gr.Row():
            with gr.Column(scale=1):
                q = gr.Textbox(value=_DEFAULT_QUESTION, label="Question", lines=2)
                d = gr.Textbox(
                    value=_DEFAULT_DOCS_TEXT,
                    label="Docs (one chunk per line: `doc_id<TAB>text`)",
                    lines=10,
                )
                b = gr.Dropdown(
                    choices=["mock", "api", "local_gpu"], value="mock", label="Backend"
                )
                btn = gr.Button("Run attribution", variant="primary")
            with gr.Column(scale=2):
                out = gr.HTML()
        btn.click(_run, inputs=[q, d, b], outputs=out)
    return demo


if __name__ == "__main__":  # pragma: no cover
    build_demo().launch(server_name="127.0.0.1")
