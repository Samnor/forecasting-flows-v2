"""Pooling ensemble members into one forecast.

Pooling the 10 seeds of a study model improved CRPS-sum by 13-24%, more than any gap between
models (results §4.6.3). Here the ensemble is part of the model: ``members`` networks are
trained and their samples form one forecast.
"""

from __future__ import annotations

import numpy as np


def pool(samples: list[np.ndarray]) -> np.ndarray:
    """Equal-weight linear pool. Each entry is [S, ...] with the same S; returns [K * S, ...].

    Concatenating equally many samples from each member is exactly a draw from the equal-weight
    mixture of their forecast distributions.
    """
    if not samples:
        raise ValueError("nothing to pool")
    if len({s.shape for s in samples}) != 1:
        raise ValueError("members must have the same sample shape for an equal-weight pool")
    return np.concatenate(samples, axis=0)
