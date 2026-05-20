"""Re-fuse D&A predictions with real JSD scores from a vLLM dump.

Reads three artifacts:
    --debug   results/paraphraseN_dna.debug.jsonl  (sim, nli, mock-jsd, fusion)
    --jsd     results/paraphraseN_dna.jsd.jsonl    (real JSD per pair)
    --testset data/paraphrase_v2/lbc_paraphrase_45.jsonl  (sample → docs.chunks)

For each (sample, statement, atom, candidate) pair, take `sim` and `nli` from
the debug log, **replace** `jsd` with the real value, re-fuse with given
weights, and re-select top-K cites per statement. Writes a fresh Prediction
JSONL ready for `--scorer prf` evaluation.

The fusion is intentionally **simple weighted-mean** here — `DynamicFusion`'s
route logic was tuned for sim+nli double-signal D&A; with a real JSD we can
ablate cleanly. Default weights `(0.3, 0.3, 0.4)` give JSD a slight lead.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from src.attribution.fusion import DynamicFusion, FusionWeights, FusionThresholds
from src.data.schema import Citation, CitationSpan, Prediction, Sample, Statement, dump_jsonl, load_jsonl
from src.data.sentence_lookup import sentence_lookup
from src.utils.text_split import text_split_by_punctuation


_MAX_CITES_PER_STATEMENT = 2  # was 3; matches Pipeline default after badcase F5 fix

# Dominant-signal → relation mapping. Set via --sig-to-relation:
#   "paraphrase" (default): sim→quotation, nli→compression, jsd→inference
#       (matches paraphrase v2 narrative; ARC-JSD detects implicit reasoning)
#   "trove":              sim→inference, nli→compression, jsd→quotation
#       (TROVE empirical: gold Quotation has the strongest ARC-JSD response
#        because direct copies are most context-dependent. See
#        scripts/analyze_trove_badcase.py for the +1.4 vs +0.3 margin gap.)
_SIG_TO_RELATION_PRESETS: dict[str, dict[str, str]] = {
    "paraphrase": {"sim": "quotation", "nli": "compression", "jsd": "inference"},
    "trove": {"sim": "inference", "nli": "compression", "jsd": "quotation"},
}


def _load_debug(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _load_jsd(path: Path) -> dict[tuple, float]:
    """Returns (sample_id, stmt_idx, atom_idx, c_idx) → jsd."""
    out: dict[tuple, float] = {}
    for r in [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]:
        out[(r["sample_id"], r["stmt_idx"], r["atom_idx"], r["c_idx"])] = float(r["jsd"])
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--debug", required=True)
    p.add_argument("--jsd", required=True)
    p.add_argument("--testset", required=True)
    p.add_argument("--out", required=True, help="Prediction JSONL output")
    p.add_argument("--fusion", choices=("simple", "dynamic"), default="dynamic",
                   help="simple = weighted-mean of (sim,nli,jsd); dynamic = route by sim/nli thresholds (matches D&A pipeline)")
    p.add_argument("--w-sim", type=float, default=0.3, help="(simple fusion only)")
    p.add_argument("--w-nli", type=float, default=0.3, help="(simple fusion only)")
    p.add_argument("--w-jsd", type=float, default=0.4, help="(simple fusion only)")
    p.add_argument("--w-balanced", type=str, default="0.33,0.33,0.34",
                   help="(dynamic) sim,nli,jsd weights when sim>=0.6")
    p.add_argument("--w-nli-dominant", type=str, default="0.15,0.7,0.15",
                   help="(dynamic) sim,nli,jsd weights when nli>=0.6 and sim<0.6")
    p.add_argument("--w-jsd-dominant", type=str, default="0.1,0.1,0.8",
                   help="(dynamic) sim,nli,jsd weights when both sim and nli low")
    p.add_argument("--threshold", type=float, default=0.0,
                   help="Minimum fused score to include a cite. 0 = always take top-K.")
    p.add_argument("--min-sim", type=float, default=0.0,
                   help="Require sim >= this for a (atom, cand) pair to be eligible "
                        "(filters NLI false positives on noisy short cands).")
    p.add_argument("--sig-to-relation", choices=tuple(_SIG_TO_RELATION_PRESETS), default="paraphrase",
                   help="Which dominant-signal → relation preset to apply when "
                        "labeling predicted citations.")
    p.add_argument("--max-cites", type=int, default=_MAX_CITES_PER_STATEMENT,
                   help="Max cites per statement (default 2; matches Pipeline after F5 fix)")
    args = p.parse_args()

    if args.fusion == "dynamic":
        def _parse(s):
            t = tuple(float(x) for x in s.split(","))
            assert len(t) == 3
            return t
        fusion = DynamicFusion(
            weights=FusionWeights(
                balanced=_parse(args.w_balanced),
                nli_dominant=_parse(args.w_nli_dominant),
                jsd_dominant=_parse(args.w_jsd_dominant),
            ),
            thresholds=FusionThresholds(),
        )
    else:
        w_sim, w_nli, w_jsd = args.w_sim, args.w_nli, args.w_jsd
        if abs(w_sim + w_nli + w_jsd - 1.0) > 1e-6:
            print(f"warn: weights sum to {w_sim+w_nli+w_jsd}, not 1.0", file=sys.stderr)
        fusion = None  # use simple weighted mean below

    debug = _load_debug(Path(args.debug))
    jsd_lookup = _load_jsd(Path(args.jsd))
    samples = load_jsonl(args.testset, Sample)
    samples_by_id = {s.sample_id: s for s in samples}  # type: ignore

    # Index debug by sample_id → list of statement entries
    by_sample: dict[str, list[dict]] = defaultdict(list)
    for d in debug:
        sid = d.get("sample_id")
        if sid is None:
            continue
        by_sample[sid].append(d)

    n_jsd_missing = 0
    n_jsd_used = 0
    preds: list[Prediction] = []
    for sample in samples:  # type: ignore
        sid = sample.sample_id
        dataset = str((sample.meta or {}).get("dataset", "paraphrase_v2"))
        stmt_entries = sorted(by_sample.get(sid, []), key=lambda d: d["stmt_idx"])
        if not stmt_entries:
            preds.append(Prediction(
                sample_id=sid, idx=0, dataset=dataset,
                query=sample.question, answer=sample.answer,
                prediction=sample.answer, statements=[], predicted_citations=[],
            ))
            continue

        # Per-sentence lookup that mirrors what `Pipeline.run()` builds: TROVE
        # uses each input chunk as one sentence (chunk_id `trove::<doc>-<sent>`);
        # other datasets fall through to punctuation split + `sent::N` ids.
        sents_lookup = sentence_lookup(sample)
        by_cidx = {row["c_idx"]: row for row in sents_lookup}

        statements: list[Statement] = []
        pred_cites: list[Citation] = []
        for d in stmt_entries:
            stmt_text = d["stmt_text"]
            # Per-c_idx max fused score across atoms + dominant signal for
            # relation labeling (sim→quotation, nli→compression, jsd→inference).
            best_per_cidx: dict[int, tuple[float, str]] = {}
            for atom_idx, atom_log in enumerate(d.get("topk_per_atom", []) or []):
                for cand in atom_log.get("candidates", []):
                    c_idx = cand["c_idx"]
                    sim = float(cand["sim"])
                    nli = float(cand["nli"])
                    key = (sid, d["stmt_idx"], atom_idx, c_idx)
                    if key in jsd_lookup:
                        jsd = jsd_lookup[key]
                        n_jsd_used += 1
                    else:
                        jsd = 0.0
                        n_jsd_missing += 1
                    sigs = {"sim": sim, "nli": nli, "jsd": jsd}
                    if sim < args.min_sim:
                        # Sim gate: cand fails the surface-overlap floor; skip
                        # regardless of fusion score. Cuts NLI judge false
                        # positives on noisy short candidates.
                        continue
                    fused = fusion.fuse(sigs)[0] if fusion is not None else (w_sim * sim + w_nli * nli + w_jsd * jsd)
                    if fused >= args.threshold and fused > best_per_cidx.get(c_idx, (-1.0, ""))[0]:
                        dom = max(sigs, key=lambda k: sigs[k])
                        best_per_cidx[c_idx] = (float(fused), dom)

            ordered = sorted(
                best_per_cidx.keys(), key=lambda c: (-best_per_cidx[c][0], c)
            )[:args.max_cites]
            new_cites = []
            for c_idx in ordered:
                row = by_cidx.get(c_idx)
                if row is None:
                    continue
                new_cites.append(CitationSpan(
                    st_sent=int(row["c_idx"]),
                    ed_sent=int(row["c_idx"]),
                    start_char=int(row["start_idx"]),
                    end_char=int(row["end_idx"]),
                    cite=str(row["content"]),
                ))
            statements.append(Statement(statement=stmt_text, citation=new_cites))
            # Per-cite Citation with dominant-signal-derived relation, so the
            # TROVE-style Relation scorer can match labels per chunk.
            for c_idx in ordered:
                row = by_cidx.get(c_idx)
                if row is None:
                    continue
                _, dom_sig = best_per_cidx[c_idx]
                pred_cites.append(Citation(
                    chunk_ids=[row["chunk_id"]],
                    relation=_SIG_TO_RELATION_PRESETS[args.sig_to_relation].get(dom_sig, "quotation"),
                ))

        preds.append(Prediction(
            sample_id=sid, idx=0, dataset=dataset,
            query=sample.question, answer=sample.answer,
            prediction=sample.answer, statements=statements, predicted_citations=pred_cites,
        ))

    n = dump_jsonl(preds, args.out)
    print(f"[ok] wrote {n} predictions to {args.out}")
    if args.fusion == "simple":
        print(f"     simple fuse w=(sim={args.w_sim}, nli={args.w_nli}, jsd={args.w_jsd}), threshold={args.threshold}")
    else:
        print(f"     DynamicFusion balanced={args.w_balanced} nli_dom={args.w_nli_dominant} jsd_dom={args.w_jsd_dominant}, threshold={args.threshold}")
    print(f"     JSD lookup: {n_jsd_used} hits, {n_jsd_missing} misses (missing → jsd=0)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
