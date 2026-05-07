"""Citation evaluation metrics dispatcher.

Official LongBench-Cite scoring lives in `src.eval.llm_judge`.
Legacy chunk-set PRF (for hand-built fixtures) lives in `src.eval.legacy_prf`.

Re-exports the legacy functions here for backward import compatibility.
"""

from __future__ import annotations

from src.eval.legacy_prf import citation_prf, trust_classification_acc

__all__ = ["citation_prf", "trust_classification_acc"]
