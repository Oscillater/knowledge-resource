"""Dump ARC-JSD scores for all (atom, candidate-chunk) pairs in a D&A debug
trace. Server-side script; needs vLLM GPU.

ARC-JSD (Li et al. 2025, arXiv:2505.16415) algorithm:
    For target chunk c_i in C, JSD(c_i) = Σ_{j} JSD( P(r_j | C, Q) || P(r_j | C\\c_i, Q) )
    where R = atom (the response we are attributing).

    C = ALL top-K BGE-prefiltered candidates for the same atom (≈ 10 sentences).
    The ablation removes c_i from C while keeping the other ~9 in.

    Compare to our earlier (wrong) implementation that used "Q + chunk + atom" vs
    "Q + atom" with only first-token logprobs — that signal was near-noise.

Inputs:
    --debug    results/paraphraseN_dna.debug.jsonl
    --testset  data/paraphrase_v2/lbc_paraphrase_45.jsonl  (provides Q + sentence chunks)
    --out      JSD jsonl output

Resumable: skips pairs already in `--out`. Pass `--no-resume` to overwrite.

Usage on server:
    set -a && source .env.local && set +a
    CUDA_VISIBLE_DEVICES=1 uv run --no-sync python scripts/dump_jsd.py \\
        --debug results/paraphrase45_dna.debug.jsonl \\
        --testset data/paraphrase_v2/lbc_paraphrase_45.jsonl \\
        --out results/paraphrase45_dna.jsd.jsonl \\
        --batch 32 --max-model-len 4096
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from src.attribution.signals.jsd_vllm import VLLMJSD
from src.data.sentence_lookup import sentence_lookup


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--debug", required=True)
    p.add_argument("--testset", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=32, help="ARC-JSD pairs per vLLM generate (= 2x prompts)")
    p.add_argument("--model", default=None)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--no-resume", action="store_true")
    args = p.parse_args()

    debug = _load_jsonl(Path(args.debug))
    samples_by_id = {s["sample_id"]: s for s in _load_jsonl(Path(args.testset))}

    # Build work items: (sample_id, stmt_idx, atom_idx, target_c_idx, atom_text,
    # all_candidate_texts (list of K), target_local_idx_in_list, question)
    work: list[dict] = []
    for d in debug:
        sid = d.get("sample_id")
        if sid is None or sid not in samples_by_id:
            continue
        sample = samples_by_id[sid]
        question = sample.get("question", "")
        # Build c_idx -> text via the same dispatch the pipeline uses
        # (TROVE: flat per-doc sentence chunks; legacy: punctuation split).
        sents = sentence_lookup(sample)
        text_by_cidx = {row["c_idx"]: row["content"] for row in sents}
        topk = d.get("topk_per_atom", []) or []
        for atom_idx, atom_log in enumerate(topk):
            atom_text = atom_log.get("atom") or ""
            cands = atom_log.get("candidates", [])
            # Build the candidate-text list in stable order (by c_idx ascending).
            cand_idx_list = sorted([c["c_idx"] for c in cands if c.get("c_idx") is not None])
            cand_texts = [text_by_cidx.get(ci, "") for ci in cand_idx_list]
            for c_idx in cand_idx_list:
                target_local_idx = cand_idx_list.index(c_idx)
                work.append({
                    "sample_id": sid,
                    "stmt_idx": d["stmt_idx"],
                    "atom_idx": atom_idx,
                    "c_idx": c_idx,
                    "atom": atom_text,
                    "candidates": cand_texts,
                    "target_local_idx": target_local_idx,
                    "question": question,
                })

    print(f"loaded {len(work)} ARC-JSD work items")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple] = set()
    if args.no_resume and out_path.exists():
        out_path.unlink()
    elif out_path.exists():
        for r in _load_jsonl(out_path):
            done.add((r["sample_id"], r["stmt_idx"], r["atom_idx"], r["c_idx"]))
        print(f"resume: {len(done)} pairs already done, skipping")

    pending = [w for w in work if (w["sample_id"], w["stmt_idx"], w["atom_idx"], w["c_idx"]) not in done]
    print(f"pending: {len(pending)} pairs (= {2*len(pending)} vLLM forwards)")
    if not pending:
        print("nothing to do.")
        return 0

    scorer = VLLMJSD(
        model_path=args.model,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )

    t0 = time.time()
    n_done = 0
    with out_path.open("a", encoding="utf-8") as f:
        for batch_start in range(0, len(pending), args.batch):
            batch = pending[batch_start : batch_start + args.batch]
            items = [(w["question"], w["atom"], w["candidates"], w["target_local_idx"]) for w in batch]
            scores = scorer.score_arcjsd_batch(items)
            for w, s in zip(batch, scores):
                f.write(json.dumps({
                    "sample_id": w["sample_id"],
                    "stmt_idx": w["stmt_idx"],
                    "atom_idx": w["atom_idx"],
                    "c_idx": w["c_idx"],
                    "jsd": float(s),
                }, ensure_ascii=False) + "\n")
            f.flush()
            n_done += len(batch)
            elapsed = time.time() - t0
            rate = n_done / max(1e-6, elapsed)
            eta = (len(pending) - n_done) / max(1e-6, rate)
            print(f"  [{n_done}/{len(pending)}]  rate={rate:.1f} pair/s  eta={eta/60:.1f} min", flush=True)

    print(f"\n[ok] dumped {n_done} ARC-JSD scores to {out_path} in {(time.time()-t0)/60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
