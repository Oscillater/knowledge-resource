"""Dynamic-weight fusion of (sim, nli, jsd) signals.

Routing rules (from plan.md §5.3):
  * Sim high              → balanced average (all three signals agree-ish)
  * Sim low + NLI high    → NLI dominates (paraphrase/inference case)
  * Both low              → JSD takes over (semantic mismatch but logit shift)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Route = Literal["balanced", "nli_dominant", "jsd_dominant"]


@dataclass
class FusionWeights:
    balanced: tuple[float, float, float] = (1 / 3, 1 / 3, 1 / 3)
    nli_dominant: tuple[float, float, float] = (0.15, 0.7, 0.15)
    jsd_dominant: tuple[float, float, float] = (0.1, 0.1, 0.8)


@dataclass
class FusionThresholds:
    sim_high: float = 0.6
    nli_high: float = 0.6


@dataclass
class DynamicFusion:
    weights: FusionWeights = field(default_factory=FusionWeights)
    thresholds: FusionThresholds = field(default_factory=FusionThresholds)

    def route(self, sim: float, nli: float) -> Route:
        if sim >= self.thresholds.sim_high:
            return "balanced"
        if nli >= self.thresholds.nli_high:
            return "nli_dominant"
        return "jsd_dominant"

    def fuse(self, signals: dict[str, float]) -> tuple[float, Route]:
        sim = float(signals.get("sim", 0.0))
        nli = float(signals.get("nli", 0.0))
        jsd = float(signals.get("jsd", 0.0))
        r = self.route(sim, nli)
        ws = getattr(self.weights, r)
        score = ws[0] * sim + ws[1] * nli + ws[2] * jsd
        return float(score), r
