"""Gradio demo: end-to-end attribution with per-atom red/yellow/green highlighting.

Hover any colored span to see the top-3 supporting chunks and per-signal scores.
The atom-vs-chunk score matrix is collapsible at the bottom for power-user inspection.

Color tiers (per atom × best chunk):
  * **red**    — NLI < 0.15  (model believes the chunk *contradicts* the claim)
  * **green**  — fused ≥ 0.6 (strong support)
  * **yellow** — fused ≥ 0.3 (weak support)
  * **gray**   — otherwise   (unsupported)

Default backend auto-selects:
  * "api"   if `YUNWU_API_KEY` or `OPENAI_API_KEY` is set,
  * "mock"  otherwise (no GPU / no network).

Run:
    uv run python -m src.demo.gradio_app
"""

from __future__ import annotations

import html
import os
import re
import tempfile
import time
from pathlib import Path
from typing import Literal

from src.attribution.fusion import DynamicFusion
from src.attribution.pipeline import Backend, Mode, Pipeline
from src.data.schema import Chunk, Doc, Sample

# -------- defaults ---------------------------------------------------------

_DEFAULT_QUESTION = (
    "What signals does the D&A framework use to attribute citations, "
    "and which one turned out to be empirically dead?"
)

# An English long-context example so the demo visually approximates the
# LongBench-Chat setting we report numbers on. Each chunk = one sentence
# tab-separated from its doc_id.
_DEFAULT_DOCS_TEXT = (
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

# Strip inline `[chunk_id]` markers before decomposing — these are useful for
# real-LLM outputs (the marker IS the citation) but they pollute MockDecomposer
# which would otherwise produce "...evidence[d1-c0]" as an "atom".
_CITE_MARKER = re.compile(r"\[[^\[\]\s]+?\]")


def _auto_backend() -> str:
    if os.environ.get("YUNWU_API_KEY") or os.environ.get("OPENAI_API_KEY"):
        return "api"
    return "mock"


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


_RED = "#ffb3b3"      # contradiction
_GREEN = "#bff5bf"    # strong support
_YELLOW = "#fff3a8"   # weak support
_GRAY = "#e5e5e5"     # unsupported


def _color(fused: float, nli: float | None = None) -> str:
    """Pick a tier color. NLI-contradict overrides everything else."""
    if nli is not None and nli < 0.15:
        return _RED
    if fused >= 0.6:
        return _GREEN
    if fused >= 0.3:
        return _YELLOW
    return _GRAY


def _render(
    sample: Sample,
    backend: Backend,
    mode: Mode = "dna",
) -> str:
    """Render: each atom = one colored span; hover shows top chunks + signals.

    We do *not* delegate to `Pipeline.run()` here because that hides per-(atom,
    chunk) signal scores behind the fusion+selection step. The demo needs the
    full score matrix to render the hover tooltip and the debug table.
    Instead, we build the same retrieval/decompose/score stack manually using
    the `Pipeline`'s pre-loaded components.
    """
    pipe = Pipeline(compute_backend=backend, mode=mode)
    pipe.retriever.index(sample.docs)
    chunks = pipe.retriever.retrieve(sample.question, k=pipe.top_k)
    raw_answer = sample.answer or pipe.generator.generate(sample.question, chunks)
    clean_answer = _CITE_MARKER.sub("", raw_answer).strip()
    atoms = pipe.decomposer.decompose(clean_answer)
    fusion: DynamicFusion = pipe.fusion

    css = """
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

    out: list[str] = [
        css,
        f"<p class='meta'>Backend: <code>{backend}</code> · "
        f"mode: <code>{mode}</code> · "
        f"retrieved {len(chunks)} chunks · {len(atoms)} atomic facts</p>",
        "<p class='legend'>"
        f"<span style='background:{_GREEN}'>strong (fused ≥ 0.6)</span>"
        f"<span style='background:{_YELLOW}'>weak (fused ≥ 0.3)</span>"
        f"<span style='background:{_GRAY}'>unsupported (&lt; 0.3)</span>"
        f"<span style='background:{_RED}'>contradicted (NLI &lt; 0.15)</span>"
        "<span class='meta'>↑ hover any atom for evidence</span>"
        "</p>",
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

        order = sorted(range(len(chunks)), key=lambda i: -per_chunk[i][0])
        best_score = per_chunk[order[0]][0] if order else 0.0
        # Color decision: use the best-chunk's NLI for the contradiction check.
        best_nli = per_chunk[order[0]][2]["nli"] if order else None
        bg = _color(best_score, best_nli)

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

        # Debug-matrix row: per-chunk fused score + signal breakdown.
        cells = "".join(
            f"<td style='background:{_color(s, sigs['nli'])};text-align:center'>"
            f"{s:.2f}<br>"
            f"<span class='meta'>{sigs['sim']:.2f}/{sigs['nli']:.2f}/{sigs['jsd']:.2f}</span>"
            "</td>"
            for s, _, sigs in per_chunk
        )
        debug_rows.append(
            f"<tr><th style='text-align:left;max-width:280px'>"
            f"{html.escape(atom.text)}</th>{cells}</tr>"
        )

    out.append("</div>")

    if raw_answer != clean_answer:
        out.append(
            "<details><summary>Show raw generator output (with original [citation] markers)</summary>"
            f"<pre style='white-space:pre-wrap'>{html.escape(raw_answer)}</pre></details>"
        )

    if debug_rows and chunks:
        header_cells = "".join(
            f"<th><code>{html.escape(c.chunk_id)}</code><br>"
            f"<span class='meta'>{html.escape(c.text[:20])}…</span></th>"
            for c in chunks
        )
        out.append(
            "<details><summary>Show full atom × chunk score matrix "
            "(cell = fused; sub = sim/nli/jsd)</summary>"
            f"<table class='dbg'><tr><th></th>{header_cells}</tr>"
            + "".join(debug_rows)
            + "</table></details>"
        )

    return "\n".join(out)


def _wrap_downloadable(html_body: str) -> tuple[str, str]:
    """Return (inline_html_for_panel, path_to_standalone_file_for_download).

    The standalone file is a self-contained HTML document the user can save
    locally; the inline body is what's rendered inside the Gradio panel.
    """
    full = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<title>D&A Attribution Demo Output</title></head>"
        f"<body style='font-family:system-ui,sans-serif;padding:20px;max-width:900px;margin:auto'>"
        f"{html_body}"
        "</body></html>"
    )
    tmp_dir = Path(tempfile.gettempdir()) / "dna_demo"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fpath = tmp_dir / f"attribution_{int(time.time()*1000)}.html"
    fpath.write_text(full, encoding="utf-8")
    return html_body, str(fpath)


def _run(
    question: str,
    docs_text: str,
    backend: str,
    mode: str,
) -> tuple[str, str]:
    """Gradio entry point. Returns (rendered_html, downloadable_file_path)."""
    sample = Sample(sample_id="demo", question=question, docs=_parse_docs(docs_text))
    try:
        body = _render(sample, backend, mode=mode)  # type: ignore[arg-type]
    except NotImplementedError as e:
        msg = f"<p style='color:#a00'><b>Backend unavailable:</b> {html.escape(str(e))}</p>"
        return _wrap_downloadable(msg)
    except RuntimeError as e:
        # Most likely: API key missing for backend="api"
        msg = (
            f"<p style='color:#a00'><b>Runtime error:</b> {html.escape(str(e))}</p>"
            "<p class='meta'>Tip: set <code>YUNWU_API_KEY</code> or "
            "<code>OPENAI_API_KEY</code> for backend=<code>api</code>.</p>"
        )
        return _wrap_downloadable(msg)
    except Exception as e:  # pragma: no cover
        return _wrap_downloadable(
            f"<p style='color:#a00'><b>Error:</b> {html.escape(repr(e))}</p>"
        )
    return _wrap_downloadable(body)


def build_demo():
    import gradio as gr

    default_backend = _auto_backend()
    backend_hint = (
        " (API key detected — defaulting to <code>api</code>)"
        if default_backend == "api"
        else " (no API key — defaulting to <code>mock</code>)"
    )

    with gr.Blocks(title="D&A Attribution Demo") as demo:
        gr.Markdown(
            "# D&A · Fine-Grained Citation Attribution Demo\n"
            "Each atomic fact is colored by its best-matching retrieved chunk. "
            "**Hover any colored span** for the top-3 supporting chunks and per-signal scores.\n\n"
            f"<small class='meta'>{backend_hint}</small>"
        )
        with gr.Row():
            with gr.Column(scale=1):
                q = gr.Textbox(value=_DEFAULT_QUESTION, label="Question", lines=2)
                d = gr.Textbox(
                    value=_DEFAULT_DOCS_TEXT,
                    label="Docs (one chunk per line: `doc_id<TAB>text`)",
                    lines=12,
                )
                with gr.Row():
                    b = gr.Dropdown(
                        choices=["mock", "api", "local_gpu"],
                        value=default_backend,
                        label="Backend",
                    )
                    m = gr.Dropdown(
                        choices=["dna", "block_dna", "lac_s", "post_lcs"],
                        value="dna",
                        label="Mode",
                    )
                btn = gr.Button("Run attribution", variant="primary")
            with gr.Column(scale=2):
                out_html = gr.HTML()
                out_file = gr.File(
                    label="Download standalone HTML",
                    interactive=False,
                )
        btn.click(_run, inputs=[q, d, b, m], outputs=[out_html, out_file])
    return demo


if __name__ == "__main__":  # pragma: no cover
    build_demo().launch(server_name="127.0.0.1")
