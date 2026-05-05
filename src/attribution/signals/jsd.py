"""JSD signal — Mock implementation.

The real signal compares model logits BEFORE vs AFTER occluding the candidate
chunk in the prompt; high Jensen-Shannon divergence ⇒ that chunk strongly
shaped the answer. That requires GPU + hidden-state hooks.

This Mock builds two deterministic pseudo-distributions per (atom, chunk) pair
from a hash of the strings, then computes JSD over them. Purpose: freeze the
contract (returns ∈ [0, 1]) and let pipeline / fusion tests run end-to-end.
"""

# TODO(server): replace with hook + occlusion forward over real model logits.
# See Phase S2 in TODO.md.

from __future__ import annotations

import hashlib

import numpy as np

from .base import SignalScorer

_VOCAB_DIM = 64
_EPS = 1e-12


def _pseudo_dist(seed: bytes) -> np.ndarray:
    """Deterministic softmax over a fixed-dim vector seeded by `seed`."""
    h = hashlib.sha256(seed).digest()
    # Repeat hash to fill _VOCAB_DIM bytes.
    raw = (h * (_VOCAB_DIM // len(h) + 1))[:_VOCAB_DIM]
    arr = np.frombuffer(raw, dtype=np.uint8).astype(np.float32) / 255.0
    arr = arr - arr.max()
    e = np.exp(arr)
    return e / e.sum()


def _jsd(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log((p + _EPS) / (m + _EPS))))
    kl_qm = float(np.sum(q * np.log((q + _EPS) / (m + _EPS))))
    # Bounded by ln(2); normalize to [0, 1].
    return max(0.0, min(1.0, 0.5 * (kl_pm + kl_qm) / np.log(2.0)))


class MockJSD(SignalScorer):
    """Deterministic mock JSD ∈ [0, 1] from hashed pseudo-logits."""

    def score(self, atom: str, chunk: str) -> float:
        # "before occlusion" = atom alone; "after occlusion" = atom + chunk.
        p = _pseudo_dist(atom.encode("utf-8"))
        q = _pseudo_dist((atom + "|" + chunk).encode("utf-8"))
        return _jsd(p, q)
