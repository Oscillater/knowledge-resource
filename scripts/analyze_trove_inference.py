"""Analyze why D&A fails on TROVE's Inference subset.

For each sample, partition gold cites by relation type, then compute Track
recall + Relation accuracy on each subset. Cross-reference with what BGE
top-10 actually surfaced + what signal scores looked like.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

from src.data.schema import Prediction, Sample, load_jsonl

GOLD = "data/trove/trove_en50.jsonl"
DEBUG = "results/_trove/dna50_api.debug.jsonl"
JSD = "results/_trove/dna50_arcjsd.jsd.jsonl"
# Best config from grid: NoJSD + trove preset, w_sim=0.5
BEST_PREDS = "results/_trove/dna50_AC2_NoJSD_ws0.50_wn0.5.preds.jsonl"


def _load_jsonl(p):
    return [json.loads(l) for l in open(p, "r", encoding="utf-8") if l.strip()]


def main():
    samples = {s.sample_id: s for s in load_jsonl(GOLD, Sample)}
    preds = {p.sample_id: p for p in load_jsonl(BEST_PREDS, Prediction)}
    debug = _load_jsonl(DEBUG)
    jsd_map = {(r["sample_id"], r["stmt_idx"], r["atom_idx"], r["c_idx"]): r["jsd"]
               for r in _load_jsonl(JSD)}
    debug_by_sid = defaultdict(list)
    for d in debug:
        debug_by_sid[d.get("sample_id", "")].append(d)

    # Per-relation track / relation counts
    by_rel: dict[str, dict] = {
        "quotation": {"gold": 0, "tracked": 0, "rel_correct": 0, "in_topk": 0},
        "compression": {"gold": 0, "tracked": 0, "rel_correct": 0, "in_topk": 0},
        "inference": {"gold": 0, "tracked": 0, "rel_correct": 0, "in_topk": 0},
    }

    # Show all inference samples for inspection
    inference_examples = []

    for sid, sample in samples.items():
        gold_rel_by_cid = {cid: c.relation for c in sample.gold_citations for cid in c.chunk_ids}
        flat = [ch for d in sample.docs for ch in d.chunks]
        pos_by_cid = {ch.chunk_id: i for i, ch in enumerate(flat)}

        pred = preds.get(sid)
        pred_rel_by_cid = {}
        if pred:
            pred_rel_by_cid = {cid: c.relation for c in pred.predicted_citations for cid in c.chunk_ids}

        # What did BGE top-10 surface?
        topk_positions = set()
        for stmt in debug_by_sid.get(sid, []):
            for atom_log in stmt.get("topk_per_atom", []) or []:
                for cand in atom_log.get("candidates", []):
                    topk_positions.add(cand["c_idx"])

        for cid, rel in gold_rel_by_cid.items():
            by_rel[rel]["gold"] += 1
            pos = pos_by_cid.get(cid)
            if pos in topk_positions:
                by_rel[rel]["in_topk"] += 1
            if cid in pred_rel_by_cid:
                by_rel[rel]["tracked"] += 1
                if pred_rel_by_cid[cid] == rel:
                    by_rel[rel]["rel_correct"] += 1

        # Capture inference examples
        for cid, rel in gold_rel_by_cid.items():
            if rel == "inference":
                pos = pos_by_cid.get(cid)
                if pos is None:
                    continue
                # Find sim/nli/jsd for this gold across all atom contexts
                signals_for_gold = []
                for stmt in debug_by_sid.get(sid, []):
                    for atom_idx, atom_log in enumerate(stmt.get("topk_per_atom", []) or []):
                        for cand in atom_log.get("candidates", []):
                            if cand["c_idx"] == pos:
                                jsd_val = jsd_map.get((sid, stmt["stmt_idx"], atom_idx, cand["c_idx"]))
                                signals_for_gold.append({
                                    "atom": atom_log.get("atom", "")[:80],
                                    "sim": cand["sim"], "nli": cand["nli"],
                                    "arcjsd": jsd_val,
                                    "fusion": cand["fusion"],
                                })
                inference_examples.append({
                    "sid": sid,
                    "target": sample.answer[:120],
                    "gold_cite_text": flat[pos].text[:150],
                    "gold_cid": cid,
                    "pos": pos,
                    "n_cands": len(flat),
                    "in_topk": pos in topk_positions,
                    "predicted": cid in pred_rel_by_cid,
                    "predicted_rel": pred_rel_by_cid.get(cid),
                    "signals": signals_for_gold,
                })

    print("=== TROVE relation breakdown (best config: NoJSD + trove preset, w_sim=0.5) ===")
    print(f"{'gold rel':12s} {'n_gold':>7s} {'in_topk':>8s} {'tracked':>8s} {'rel_corr':>9s}  Recall_track  Rel_acc")
    for rel in ("quotation", "compression", "inference"):
        s = by_rel[rel]
        recall = s["tracked"] / max(s["gold"], 1)
        rel_acc = s["rel_correct"] / max(s["tracked"], 1)
        in_topk_rate = s["in_topk"] / max(s["gold"], 1)
        print(f"{rel:12s} {s['gold']:>7d} {s['in_topk']:>8d} {s['tracked']:>8d} {s['rel_correct']:>9d}    {recall:.3f}        {rel_acc:.3f}  (topk_recall={in_topk_rate:.3f})")

    print(f"\n=== All {len(inference_examples)} TROVE Inference gold cites ===")
    for ex in inference_examples[:20]:
        topk_mark = "Y" if ex["in_topk"] else "N"
        pred_mark = "Y" if ex["predicted"] else "N"
        print(f"\n  sid={ex['sid'][:12]} pos={ex['pos']}/{ex['n_cands']} in_topk={topk_mark} predicted={pred_mark} pred_rel={ex['predicted_rel']}")
        print(f"    target: {ex['target']!r}")
        print(f"    gold:   {ex['gold_cite_text']!r}")
        if ex["signals"]:
            for s in ex["signals"][:2]:
                jsd = "na" if s["arcjsd"] is None else f"{s['arcjsd']:.2f}"
                print(f"      atom='{s['atom']}' sim={s['sim']:.2f} nli={s['nli']:.2f} arcjsd={jsd} fusion={s['fusion']:.2f}")


if __name__ == "__main__":
    main()
