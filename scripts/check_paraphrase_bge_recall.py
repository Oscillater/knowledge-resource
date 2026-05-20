"""Check BGE-small top-K recall on paraphrase v2 by difficulty bucket.

For each sample, look at which gold sentence c_idx the pipeline saw in BGE
top-10 vs missed entirely. Quantifies whether BGE was the bottleneck on
synonym / compress / inference too.
"""
from __future__ import annotations

import json
from collections import defaultdict

from src.data.schema import Sample, load_jsonl

GOLD = "data/paraphrase_v2/lbc_paraphrase_58.jsonl"
DEBUG = "results/paraphrase58_dna.debug.jsonl"


def _load_jsonl(p):
    return [json.loads(l) for l in open(p, "r", encoding="utf-8") if l.strip()]


def main():
    samples = {s.sample_id: s for s in load_jsonl(GOLD, Sample)}
    debug = _load_jsonl(DEBUG)
    debug_by_sid = defaultdict(list)
    for d in debug:
        debug_by_sid[d.get("sample_id", "")].append(d)

    by_diff = defaultdict(lambda: {"n_gold_chunks": 0, "n_in_topk": 0, "n_samples": 0})

    for sid, sample in samples.items():
        diff = str(sample.meta.get("difficulty", "?"))
        by_diff[diff]["n_samples"] += 1

        # Paraphrase v2 chunk_id format is "sent::N"; extract N
        gold_pos = set()
        for c in sample.gold_citations:
            for cid in c.chunk_ids:
                if cid.startswith("sent::"):
                    try:
                        gold_pos.add(int(cid.split("::")[1]))
                    except ValueError:
                        pass

        # Collect what BGE top-K surfaced across all atoms
        topk_positions = set()
        for stmt in debug_by_sid.get(sid, []):
            for atom_log in stmt.get("topk_per_atom", []) or []:
                for cand in atom_log.get("candidates", []):
                    topk_positions.add(cand["c_idx"])

        by_diff[diff]["n_gold_chunks"] += len(gold_pos)
        by_diff[diff]["n_in_topk"] += len(gold_pos & topk_positions)

    print("=== BGE-small top-10 recall on paraphrase v2 (per bucket) ===")
    print(f"{'difficulty':12s} {'samples':>8s} {'gold_cites':>11s} {'in_topk':>9s}  topk_recall")
    for diff in ("synonym", "compress", "inference"):
        s = by_diff[diff]
        recall = s["n_in_topk"] / max(s["n_gold_chunks"], 1)
        print(f"{diff:12s} {s['n_samples']:>8d} {s['n_gold_chunks']:>11d} {s['n_in_topk']:>9d}    {recall:.3f}")

    # Also for comparison TROVE numbers
    print()
    print("=== TROVE BGE-small top-10 recall (from analyze_trove_inference.py) ===")
    print(f"  quotation   : 0.905")
    print(f"  compression : 0.462")
    print(f"  inference   : 0.500")


if __name__ == "__main__":
    main()
