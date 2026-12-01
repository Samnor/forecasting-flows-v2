"""Forecast post-processing that uses only the past, so it is part of the forecasting rule.

``zero_gate``: Solar power is exactly zero at night, but no trained model samples exact zeros
(results §4.6.5). The gate marks a future cell as a structural zero when that series was exactly
zero at the same position of the cycle (e.g. the same hour) in each of the previous ``days``
periods. Gated cells are set to 0 in every sample; the other cells are left as sampled. Because
the mask depends only on the history, applying it to saved samples gives exactly the forecasts
of a model that applies it at sampling time.
"""

from __future__ import annotations

import numpy as np


def zero_gate(history: np.ndarray, horizon: int, period: int = 24, days: int = 7) -> np.ndarray:
    """history [T, N] -> boolean mask [horizon, N] of structural zeros."""
    T, N = history.shape
    mask = np.ones((horizon, N), dtype=bool)
    for t in range(horizon):
        first = t // period + 1  # the most recent period that is already in the past
        idx = T + t - period * np.arange(first, first + days)
        if idx.min() < 0:
            mask[t] = False
            continue
        mask[t] = (history[idx] == 0).all(axis=0)
    return mask


def apply_zero_gate(samples: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """samples [S, H, N], mask [H, N] -> samples with the masked cells set to 0."""
    return np.where(mask[None], 0.0, samples).astype(samples.dtype)


def dataset_zero_gates(name: str, days: int = 7) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """(gate mask [H, N], target [H, N]) for every test window of a dataset."""
    from .data import load_dataset

    ds = load_dataset(name)
    return ([zero_gate(w[: -ds.horizon], ds.horizon, ds.periods[0], days) for w in ds.test_windows],
            [w[-ds.horizon :] for w in ds.test_windows])
