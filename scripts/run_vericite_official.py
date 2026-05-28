"""Wrap VeriCite (vendor) on an ASQA subset and convert output to our Prediction format.

Pipeline:
  1. Slice ALCE-ASQA top-100 JSON to first N samples → temp file.
  2. Subprocess-call `vendor/vericite/vericite.py` with that file. Vendor
     produces `result/<name>.json` of shape ``{args, data: [eval_item, ...]}``,
     where each item carries the final refined answer in `eval_item["output"]`
     (with inline `[N]` doc-marker citations).
  3. Parse each `output` into our `Statement` list + `CitationSpan`s, build
     a `Prediction` per sample. The doc-id mapping is `[N]` → 1-indexed slot
     in `eval_item["docs"]`, mirrored against our `src.data.asqa` adapter's
     `doc_id = f"asqa::{sample_id}::d{N-1}"`.
  4. Write Prediction JSONL — feed straight into `scripts/run_eval.py`
     `--scorer minicheck` (or `llm-judge`).

Why subprocess instead of `import + call`: vendor depends on `vllm` and
`nltk` which we don't ship in our top-level env (`pyproject.toml` keeps
vllm under the `gpu` extra). Subprocess lets the GPU server run vendor in
its own conda env without polluting ours.

Usage::

    uv run python scripts/run_vericite_official.py \\
        --asqa-eval-file data/asqa/asqa_eval_gtr_top100.json \\
        --limit 200 \\
        --model meta-llama/Meta-Llama-3-8B-Instruct \\
        --nli google/t5_xxl_true_nli_mixture \\
        --out results/b7_vericite_asqa200.preds.jsonl

`--vendor-python` (default `python`) selects the Python interpreter on the
GPU server (commonly a conda env with vllm + nltk + torch installed).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from src.data.asqa import load_asqa
from src.data.schema import Citation, CitationSpan, Prediction, Statement, dump_jsonl

VENDOR_DIR = Path(__file__).resolve().parent.parent / "vendor" / "vericite"

# Vendor writes `result/<dataset>-<model_slug>-<tag>-shot{S}-ndoc{N}-{seed}.json`
_VENDOR_RESULT_TEMPLATE = "{dataset}-{model_slug}-{tag}-shot{shot}-ndoc{ndoc}-{seed}.json"

# `[N]` cite marker (1-indexed doc slot). Allow multiple per claim like `[1][2]`.
_CITE_RE = re.compile(r"\[(\d+)\]")

# Cheap sentence splitter so we don't pull in nltk here. Vendor uses nltk only
# inside vericite.py's filter_*; the wrapper just needs to chop the final answer.
_SENT_END_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def _slice_asqa(input_path: Path, limit: int, out_path: Path) -> int:
    """Write first `limit` ALCE records to `out_path`. Returns count written."""
    data = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{input_path}: expected top-level list, got {type(data).__name__}")
    sliced = data[:limit]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(sliced), encoding="utf-8")
    return len(sliced)


def _model_slug(model_path: str) -> str:
    """Vendor's name-mangling: `meta-llama/Meta-Llama-3-8B-Instruct` → `Meta-Llama-3-8B-Instruct`."""
    return model_path.split("/")[-1] if "/" in model_path else model_path


def _run_vendor(
    *,
    vendor_python: str,
    eval_file: Path,
    prompt_file: Path,
    dataset_name: str,
    tag: str,
    model: str,
    nli: str,
    shot: int,
    ndoc: int,
    seed: int,
    temperature: float,
    top_p: float,
    top_k: int,
    max_new_tokens: int,
) -> Path:
    """Run vendor's vericite.py and return the path to its result JSON."""
    result_dir = VENDOR_DIR / "result"
    result_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        vendor_python,
        "vericite.py",
        "--dataset_name", dataset_name,
        "--prompt_file", str(prompt_file.relative_to(VENDOR_DIR)) if prompt_file.is_relative_to(VENDOR_DIR) else str(prompt_file),
        "--eval_file", str(eval_file.resolve()),
        "--tag", tag,
        "--shot", str(shot),
        "--ndoc", str(ndoc),
        "--seed", str(seed),
        "--model", model,
        "--nli", nli,
        "--temperature", str(temperature),
        "--top_p", str(top_p),
        "--top_k", str(top_k),
        "--max_new_tokens", str(max_new_tokens),
    ]
    print(f"[run] cd {VENDOR_DIR} && {' '.join(cmd)}", file=sys.stderr)
    # cwd=VENDOR_DIR so vendor's relative paths (prompts/, result/) resolve.
    subprocess.run(cmd, cwd=VENDOR_DIR, check=True)

    expected = result_dir / _VENDOR_RESULT_TEMPLATE.format(
        dataset=dataset_name,
        model_slug=_model_slug(model),
        tag=tag,
        shot=shot,
        ndoc=ndoc,
        seed=seed,
    )
    if not expected.exists():
        raise RuntimeError(
            f"Vendor finished but expected output not found: {expected}. "
            f"Check {result_dir} for the actual filename."
        )
    return expected


def _parse_cited_answer(
    output: str,
    sample_id: str,
    ndoc: int,
) -> tuple[list[Statement], list[Citation]]:
    """Parse vendor's `[N]` cited answer into our Statement + Citation structures.

    Splits the output into sentences (cheap regex), maps every `[N]` to a doc
    slot, and builds:
      * `Statement.statement`  = sentence text (cite markers stripped)
      * `Statement.citation`   = list[CitationSpan] (`cite` field = the cited
                                  marker text "[N]" itself; sentence-level
                                  spans, not character-precise — VeriCite is
                                  free-form gen and we don't have token offsets
                                  back to source)
      * top-level `predicted_citations` = one Citation per (statement, doc-slot)
                                  with `chunk_ids = ["asqa::<sample_id>::d<N-1>"]`

    Doc indices outside [1..ndoc] are dropped with a warning (vendor occasionally
    over-cites).
    """
    sents = [s.strip() for s in _SENT_END_RE.split(output.strip()) if s.strip()]

    statements: list[Statement] = []
    pred_cites: list[Citation] = []
    cursor = 0  # rolling char offset into output for span anchoring

    for s_idx, sent in enumerate(sents):
        cite_markers = _CITE_RE.findall(sent)
        doc_slots: list[int] = []
        for m in cite_markers:
            n = int(m)
            if 1 <= n <= ndoc:
                doc_slots.append(n - 1)  # 0-indexed
        # Sentence text without cite markers — what gets shown to the user.
        clean = _CITE_RE.sub("", sent).strip()
        statement_text = clean if clean else sent

        # Sentence-level CitationSpan (we lack per-cite char offsets). All cites
        # in the same sentence share st_sent == ed_sent == s_idx.
        spans: list[CitationSpan] = []
        for doc_n in doc_slots:
            cite_marker = f"[{doc_n + 1}]"
            spans.append(
                CitationSpan(
                    st_sent=s_idx,
                    ed_sent=s_idx,
                    start_char=cursor,
                    end_char=cursor + len(sent),
                    cite=cite_marker,
                )
            )
            pred_cites.append(
                Citation(
                    chunk_ids=[f"asqa::{sample_id}::d{doc_n}"],
                    relation="quotation",  # VeriCite doesn't predict relations
                )
            )

        statements.append(Statement(statement=statement_text, citation=spans))
        cursor += len(sent) + 1  # +1 for whitespace between sentences

    return statements, pred_cites


def vendor_json_to_predictions(
    vendor_json_path: Path,
    ndoc: int,
) -> list[Prediction]:
    raw = json.loads(vendor_json_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = raw.get("data") or []
    else:
        items = raw  # tolerate flat-list variants
    preds: list[Prediction] = []
    for idx, item in enumerate(items):
        raw_sid = item.get("sample_id")
        sample_id = f"asqa::{raw_sid}"
        output = (item.get("output") or "").strip()
        statements, pred_cites = _parse_cited_answer(output, str(raw_sid), ndoc)
        preds.append(
            Prediction(
                idx=idx,
                dataset="asqa",
                query=(item.get("question") or "").strip(),
                answer=(item.get("answer") or "").strip(),
                prediction=output,
                statements=statements,
                sample_id=sample_id,
                predicted_citations=pred_cites,
            )
        )
    return preds


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--asqa-eval-file",
        default="data/asqa/asqa_eval_gtr_top100.json",
        help="ALCE asqa_eval_gtr_top100.json path (top-level list of records)",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=200,
        help="how many records to keep from the top (default 200 for B7)",
    )
    p.add_argument(
        "--prompt-file",
        default=None,
        help="vendor prompts/*.json (default: prompts/asqa_vericite.json relative to vendor/)",
    )
    p.add_argument("--model", required=True, help="vendor --model (vLLM path)")
    p.add_argument("--nli", required=True, help="vendor --nli (TRUE-T5-XXL or compatible)")
    p.add_argument("--tag", default="vericite")
    p.add_argument("--dataset-name", default="asqa")
    p.add_argument("--shot", type=int, default=2)
    p.add_argument("--ndoc", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=1)
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument(
        "--vendor-python",
        default="python",
        help="python interpreter to invoke vendor with (use the GPU server's conda env)",
    )
    p.add_argument(
        "--skip-vendor",
        action="store_true",
        help="don't run vendor; just convert an existing result JSON to Prediction JSONL",
    )
    p.add_argument(
        "--vendor-result",
        default=None,
        help="(--skip-vendor) path to vendor's result/<name>.json; will be inferred if omitted",
    )
    p.add_argument("--out", required=True, help="Prediction JSONL output path")
    p.add_argument(
        "--also-load-samples",
        action="store_true",
        help="ALSO emit data/asqa/asqa_<limit>_samples.jsonl (Sample JSONL via "
        "src.data.asqa) so our M2 pipeline can run on the exact same subset.",
    )
    args = p.parse_args()

    asqa_eval_path = Path(args.asqa_eval_file).resolve()
    if not asqa_eval_path.exists():
        print(f"ERROR: {asqa_eval_path} not found", file=sys.stderr)
        return 1

    # 1. Slice subset for vendor.
    subset_path = asqa_eval_path.with_name(f"asqa_eval_gtr_top100_first{args.limit}.json")
    if not args.skip_vendor:
        n = _slice_asqa(asqa_eval_path, args.limit, subset_path)
        print(f"[slice] {n} → {subset_path}", file=sys.stderr)

    # 1b. Optionally emit our internal Sample JSONL of the same subset so the
    # D&A pipeline can be run on the *exact* same examples.
    if args.also_load_samples:
        sample_out = Path("data/asqa") / f"asqa_first{args.limit}_samples.jsonl"
        samples = load_asqa(asqa_eval_path, top_k=args.ndoc, limit=args.limit)
        dump_jsonl(samples, sample_out)
        print(f"[samples] {len(samples)} → {sample_out}", file=sys.stderr)

    # 2. Vendor run.
    prompt_file = (
        Path(args.prompt_file).resolve()
        if args.prompt_file
        else VENDOR_DIR / "prompts" / "asqa_vericite.json"
    )

    if args.skip_vendor:
        if args.vendor_result:
            vendor_out = Path(args.vendor_result).resolve()
        else:
            vendor_out = VENDOR_DIR / "result" / _VENDOR_RESULT_TEMPLATE.format(
                dataset=args.dataset_name,
                model_slug=_model_slug(args.model),
                tag=args.tag,
                shot=args.shot,
                ndoc=args.ndoc,
                seed=args.seed,
            )
        if not vendor_out.exists():
            print(f"ERROR: --skip-vendor but {vendor_out} not found", file=sys.stderr)
            return 1
        print(f"[skip-vendor] reading {vendor_out}", file=sys.stderr)
    else:
        vendor_out = _run_vendor(
            vendor_python=args.vendor_python,
            eval_file=subset_path,
            prompt_file=prompt_file,
            dataset_name=args.dataset_name,
            tag=args.tag,
            model=args.model,
            nli=args.nli,
            shot=args.shot,
            ndoc=args.ndoc,
            seed=args.seed,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
        )

    # 3. Convert.
    preds = vendor_json_to_predictions(vendor_out, ndoc=args.ndoc)
    n_written = dump_jsonl(preds, args.out)
    print(f"[ok] wrote {n_written} Predictions → {args.out}", file=sys.stderr)
    print(
        f"[next] uv run python scripts/run_eval.py --scorer minicheck "
        f"--predictions {args.out} --out {Path(args.out).with_suffix('.minicheck.score.json')}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
