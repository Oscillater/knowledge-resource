"""Grid search for fusion thresholds on a dev split.

Uses pre-computed signal scores per (sample, atom, chunk) tuple so a single
search doesn't re-run NLI/Sim/JSD inference. Returns the best
(thresholds, decision_threshold) by atom-level F1.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

from src.data.schema import Citation, Prediction, Sample
from src.eval.metrics import citation_prf

from .fusion import DynamicFusion, FusionThresholds

# Signal record: sample_id -> atom_id -> chunk_id -> {"sim","nli","jsd"}
SignalDB = dict[str, dict[str, dict[str, dict[str, float]]]]


@dataclass
class TuneResult:
    sim_high: float
    nli_high: float
    decision_th: float
    f1: float


def _predict_with(
    samples: list[Sample],
    signals: SignalDB,
    fusion: DynamicFusion,
    decision_th: float,
) -> list[Prediction]:
    out: list[Prediction] = []
    for s in samples:
        atom_signals = signals.get(s.sample_id, {})
        cits: list[Citation] = []
        for atom_id, per_chunk in atom_signals.items():
            kept: list[str] = []
            for chunk_id, sigs in per_chunk.items():
                score, _ = fusion.fuse(sigs)
                if score >= decision_th:
                    kept.append(chunk_id)
            if kept:
                cits.append(Citation(chunk_ids=kept, atom_id=atom_id))
        out.append(Prediction(sample_id=s.sample_id, predicted_citations=cits))
    return out


def grid_search(
    dev_samples: list[Sample],
    signals: SignalDB,
    sim_grid: list[float] | None = None,
    nli_grid: list[float] | None = None,
    decision_grid: list[float] | None = None,
) -> TuneResult:
    sim_grid = sim_grid or [0.4, 0.5, 0.6, 0.7]
    nli_grid = nli_grid or [0.4, 0.5, 0.6, 0.7]
    decision_grid = decision_grid or [0.3, 0.4, 0.5, 0.6]

    best = TuneResult(0.0, 0.0, 0.0, -1.0)
    for sh, nh, dt in product(sim_grid, nli_grid, decision_grid):
        fusion = DynamicFusion(thresholds=FusionThresholds(sim_high=sh, nli_high=nh))
        preds = _predict_with(dev_samples, signals, fusion, dt)
        m = citation_prf(preds, dev_samples, level="atom")
        if m["f1"] > best.f1:
            best = TuneResult(sh, nh, dt, m["f1"])
    return best
