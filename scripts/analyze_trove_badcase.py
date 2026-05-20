"""Per-sample badcase analysis for D&A on TROVE 50.

Produces a per-sample report:
  - sample_id, target_sent, gold (chunk_id → relation)
  - D&A-NoJSD pred (chunk_id → relation, fusion score)
  - D&A-Full ARC-JSD pred
  - Top-10 BGE candidates with sim/nli/jsd values for each gold chunk
  - Diagnosis: Track-miss vs Relation-miss
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from src.data.schema import Citation, Prediction, Sample, load_jsonl

GOLD = "data/trove/trove_en50.jsonl"
DEBUG = "results/_trove/dna50_api.debug.jsonl"
JSD = "results/_trove/dna50_arcjsd.jsd.jsonl"
NOJSD_PREDS = "results/_trove/dna50_api.preds.jsonl"
FULL_PREDS = "results/_trove/dna50_dna_full.preds.jsonl"


def _load_jsonl_dicts(path: str) -> list[dict]:
    return [json.loads(l) for l in open(path, "r", encoding="utf-8") if l.strip()]


def main():
    samples = {s.sample_id: s for s in load_jsonl(GOLD, Sample)}
    debug = _load_jsonl_dicts(DEBUG)
    jsd_dump = _load_jsonl_dicts(JSD)
    nojsd_preds = {p.sample_id: p for p in load_jsonl(NOJSD_PREDS, Prediction)}

    # Index JSD by (sid, stmt_idx, atom_idx, c_idx) -> jsd
    jsd_map = {(r["sample_id"], r["stmt_idx"], r["atom_idx"], r["c_idx"]): r["jsd"] for r in jsd_dump}

    # Index debug by sid
    debug_by_sid: dict = defaultdict(list)
    for d in debug:
        debug_by_sid[d.get("sample_id", "")].append(d)

    # Per-sample stats
    track_miss = []
    track_hit_rel_miss = []
    perfect = []
    for sid, sample in samples.items():
        gold_map = {cid: c.relation for c in sample.gold_citations for cid in c.chunk_ids}
        pred = nojsd_preds.get(sid)
        if not pred:
            continue
        pred_map = {cid: c.relation for c in pred.predicted_citations for cid in c.chunk_ids}
        gold_keys = set(gold_map)
        pred_keys = set(pred_map)
        common = gold_keys & pred_keys
        rel_correct = sum(1 for k in common if pred_map[k] == gold_map[k])

        record = {
            "sid": sid,
            "n_gold": len(gold_keys),
            "n_pred": len(pred_keys),
            "n_track": len(common),
            "n_relation": rel_correct,
            "gold_map": gold_map,
            "pred_map": pred_map,
        }
        if len(common) == 0:
            track_miss.append(record)
        elif rel_correct < len(common):
            track_hit_rel_miss.append(record)
        elif len(common) == len(gold_keys) and rel_correct == len(common):
            perfect.append(record)

    print(f"=== Aggregate (n=50) ===")
    print(f"  Track miss entirely:   {len(track_miss)} samples (gold cite never in prediction)")
    print(f"  Track hit, Rel miss:   {len(track_hit_rel_miss)} samples")
    print(f"  Perfect Track+Rel:     {len(perfect)} samples")
    print()

    # ====== Focus 1: Track misses — what BGE/NLI looked like for gold candidate? ======
    print(f"=== Focus 1: Track misses (first 3) ===")
    for rec in track_miss[:3]:
        sid = rec["sid"]
        sample = samples[sid]
        flat_chunks = [ch for d in sample.docs for ch in d.chunks]
        chunk_id_by_pos = {i: ch.chunk_id for i, ch in enumerate(flat_chunks)}
        chunk_pos_by_id = {ch.chunk_id: i for i, ch in enumerate(flat_chunks)}

        print(f"\n--- sample {sid[:16]} ({len(flat_chunks)} candidates) ---")
        print(f"  target: {sample.answer[:140]!r}")
        print(f"  gold ({len(rec['gold_map'])}):")
        for cid, rel in rec["gold_map"].items():
            pos = chunk_pos_by_id.get(cid, "?")
            text = flat_chunks[pos].text if pos != "?" else ""
            print(f"    [{cid}] rel={rel}  pos={pos}/{len(flat_chunks)}")
            print(f"      text: {text[:100]!r}")
        print(f"  pred ({len(rec['pred_map'])}):")
        for cid, rel in rec["pred_map"].items():
            pos = chunk_pos_by_id.get(cid, "?")
            print(f"    [{cid}] rel={rel}  pos={pos}/{len(flat_chunks)}")

        # Look at debug log: what scores did the gold candidate get?
        sample_debug = debug_by_sid.get(sid, [])
        for stmt in sample_debug:
            for atom_idx, atom_log in enumerate(stmt.get("topk_per_atom", []) or []):
                # Find gold positions and report their sim/nli/jsd if in candidate list
                gold_positions = {chunk_pos_by_id.get(cid) for cid in rec["gold_map"]}
                # candidates contains c_idx + signal values
                for cand in atom_log.get("candidates", []):
                    if cand["c_idx"] in gold_positions:
                        jsd_val = jsd_map.get((sid, stmt["stmt_idx"], atom_idx, cand["c_idx"]))
                        print(
                            f"    >>> gold pos={cand['c_idx']} appeared in atom={atom_idx}'s top-K: "
                            f"sim={cand['sim']:.3f} nli={cand['nli']:.3f} fusion={cand['fusion']:.3f} arcjsd={jsd_val}"
                        )

    # ====== Focus 2: Track hit but relation wrong ======
    print(f"\n\n=== Focus 2: Track hits, Relation wrong (first 3) ===")
    for rec in track_hit_rel_miss[:3]:
        sid = rec["sid"]
        sample = samples[sid]
        flat_chunks = [ch for d in sample.docs for ch in d.chunks]
        chunk_pos_by_id = {ch.chunk_id: i for i, ch in enumerate(flat_chunks)}

        print(f"\n--- sample {sid[:16]} (n_gold={rec['n_gold']} n_track={rec['n_track']} n_relation={rec['n_relation']}) ---")
        print(f"  target: {sample.answer[:140]!r}")
        for cid in set(rec["gold_map"]) & set(rec["pred_map"]):
            gold_rel = rec["gold_map"][cid]
            pred_rel = rec["pred_map"][cid]
            pos = chunk_pos_by_id.get(cid, "?")
            ch_text = flat_chunks[pos].text if pos != "?" else ""
            mark = "Y" if gold_rel == pred_rel else "X"
            print(f"    [{cid}] {mark} gold={gold_rel:11s} pred={pred_rel}")
            print(f"      cand: {ch_text[:120]!r}")

            # Pull sim/nli/jsd from debug
            for stmt in debug_by_sid.get(sid, []):
                for atom_idx, atom_log in enumerate(stmt.get("topk_per_atom", []) or []):
                    for cand in atom_log.get("candidates", []):
                        if cand["c_idx"] == pos:
                            jsd_val = jsd_map.get((sid, stmt["stmt_idx"], atom_idx, cand["c_idx"]))
                            print(
                                f"      sigs: sim={cand['sim']:.3f} nli={cand['nli']:.3f} "
                                f"mock_jsd={cand['jsd']:.3f} arcjsd={'na' if jsd_val is None else f'{jsd_val:.3f}'} "
                                f"fusion={cand['fusion']:.3f}"
                            )
                            break

    # ====== Aggregate signal stats by gold relation ======
    print(f"\n\n=== Aggregate signal distribution by gold relation ===")
    by_rel = {"quotation": [], "compression": [], "inference": []}
    for sid, sample in samples.items():
        gold_pos_rel = {}
        flat_chunks = [ch for d in sample.docs for ch in d.chunks]
        chunk_pos_by_id = {ch.chunk_id: i for i, ch in enumerate(flat_chunks)}
        for cid, rel in ((cid, c.relation) for c in sample.gold_citations for cid in c.chunk_ids):
            pos = chunk_pos_by_id.get(cid)
            if pos is not None:
                gold_pos_rel[pos] = rel

        for stmt in debug_by_sid.get(sid, []):
            for atom_idx, atom_log in enumerate(stmt.get("topk_per_atom", []) or []):
                for cand in atom_log.get("candidates", []):
                    if cand["c_idx"] in gold_pos_rel:
                        rel = gold_pos_rel[cand["c_idx"]]
                        jsd_val = jsd_map.get((sid, stmt["stmt_idx"], atom_idx, cand["c_idx"]))
                        by_rel[rel].append({
                            "sim": cand["sim"],
                            "nli": cand["nli"],
                            "arcjsd": jsd_val,
                        })

    print(f"{'relation':12s} {'n':>4s}  {'sim_mean':>10s} {'nli_mean':>10s} {'arcjsd_mean':>12s}")
    for rel, rows in by_rel.items():
        if not rows:
            print(f"{rel:12s} {0:>4d}  (no gold candidates landed in BGE top-K)")
            continue
        n = len(rows)
        sm = sum(r["sim"] for r in rows) / n
        nm = sum(r["nli"] for r in rows) / n
        am = sum(r["arcjsd"] for r in rows if r["arcjsd"] is not None) / max(sum(1 for r in rows if r["arcjsd"] is not None), 1)
        print(f"{rel:12s} {n:>4d}  {sm:>10.4f} {nm:>10.4f} {am:>12.4f}")

    # Distinguishing power: non-gold candidates
    print()
    non_gold = []
    for sid, sample in samples.items():
        gold_pos = set()
        flat_chunks = [ch for d in sample.docs for ch in d.chunks]
        chunk_pos_by_id = {ch.chunk_id: i for i, ch in enumerate(flat_chunks)}
        for cid in (cid for c in sample.gold_citations for cid in c.chunk_ids):
            pos = chunk_pos_by_id.get(cid)
            if pos is not None:
                gold_pos.add(pos)
        for stmt in debug_by_sid.get(sid, []):
            for atom_idx, atom_log in enumerate(stmt.get("topk_per_atom", []) or []):
                for cand in atom_log.get("candidates", []):
                    if cand["c_idx"] not in gold_pos:
                        jsd_val = jsd_map.get((sid, stmt["stmt_idx"], atom_idx, cand["c_idx"]))
                        non_gold.append({"sim": cand["sim"], "nli": cand["nli"], "arcjsd": jsd_val})
    n = len(non_gold)
    sm = sum(r["sim"] for r in non_gold) / n
    nm = sum(r["nli"] for r in non_gold) / n
    am_vals = [r["arcjsd"] for r in non_gold if r["arcjsd"] is not None]
    am = sum(am_vals) / max(len(am_vals), 1)
    print(f"{'non-gold':12s} {n:>4d}  {sm:>10.4f} {nm:>10.4f} {am:>12.4f}")

    # Compute discrim margin for each signal
    print(f"\n=== Signal discrimination margin (gold_mean − non_gold_mean) ===")
    for rel in ("quotation", "compression", "inference"):
        if not by_rel[rel]:
            continue
        rows = by_rel[rel]
        n = len(rows)
        d_sim = sum(r["sim"] for r in rows) / n - sm
        d_nli = sum(r["nli"] for r in rows) / n - nm
        d_jsd = sum(r["arcjsd"] for r in rows if r["arcjsd"] is not None) / max(sum(1 for r in rows if r["arcjsd"] is not None), 1) - am
        print(f"gold={rel:12s}: Δsim={d_sim:+.4f}  Δnli={d_nli:+.4f}  Δarcjsd={d_jsd:+.4f}")


if __name__ == "__main__":
    main()
