"""Signal scorer abstract base."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np


class SignalScorer(ABC):
    """Score how well a chunk supports an atomic fact. Higher = more supportive."""

    @abstractmethod
    def score(self, atom: str, chunk: str) -> float: ...

    def score_batch(self, atoms: Sequence[str], chunks: Sequence[str]) -> np.ndarray:
        """Default: pairwise score on the cartesian product (len(atoms) × len(chunks))."""
        out = np.zeros((len(atoms), len(chunks)), dtype=np.float32)
        for i, a in enumerate(atoms):
            for j, c in enumerate(chunks):
                out[i, j] = self.score(a, c)
        return out
