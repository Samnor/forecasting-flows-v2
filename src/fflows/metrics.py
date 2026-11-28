"""Probabilistic forecast metrics.

- ``crps_sum``: the headline metric of Rasul et al. (2020) and V1. Matches GluonTS'
  ``m_sum_mean_wQuantileLoss``: sum the N series, then quantile-approximated CRPS normalised by
  sum |target|, aggregated over all test windows. Known to discriminate poorly (it can't see
  cross-series structure that cancels in the sum), so V2 reports it for comparability only.
- ``crps_marginal``: the same weighted quantile loss over all series individually.
- ``energy_score`` and ``variogram_score``: proper multivariate scores that do see dependence.

Shapes: target [T, N], samples [S, T, N] (numpy). Lists = several test windows.
"""

from __future__ import annotations

import numpy as np

QUANTILES = np.arange(1, 20) / 20.0


def _wql_terms(target: np.ndarray, samples: np.ndarray, quantiles=QUANTILES):
    """target [M], samples [S, M] -> (sum of quantile losses per q [Q], sum |target|)."""
    qs = np.quantile(samples, quantiles, axis=0)  # [Q, M]
    indicator = (target[None] <= qs).astype(np.float64)
    ql = 2 * np.abs((target[None] - qs) * (indicator - quantiles[:, None])).sum(axis=1)
    return ql, np.abs(target).sum()


def _aggregate(pairs) -> float:
    num = sum(p[0] for p in pairs)
    den = sum(p[1] for p in pairs)
    return float(np.mean(num / den))


def _as_list(x):
    return x if isinstance(x, (list, tuple)) else [x]


def crps_sum(targets, samples, quantiles=QUANTILES) -> float:
    return _aggregate([_wql_terms(t.sum(-1), s.sum(-1), quantiles)
                       for t, s in zip(_as_list(targets), _as_list(samples))])


def crps_marginal(targets, samples, quantiles=QUANTILES) -> float:
    return _aggregate([_wql_terms(t.reshape(-1), s.reshape(s.shape[0], -1), quantiles)
                       for t, s in zip(_as_list(targets), _as_list(samples))])


def energy_score(targets, samples, normalize: bool = True) -> float:
    """Mean over windows and time steps of ES over the N-vector. With ``normalize`` each series
    is divided by its mean |target| in the window so large series don't dominate."""
    scores = []
    for t, s in zip(_as_list(targets), _as_list(samples)):
        if normalize:
            w = np.abs(t).mean(axis=0, keepdims=True) + 1e-8
            t, s = t / w, s / w
        for k in range(t.shape[0]):
            x, y = s[:, k], t[k]  # [S, N], [N]
            term1 = np.linalg.norm(x - y[None], axis=-1).mean()
            d = x[:, None] - x[None]  # [S, S, N]
            term2 = np.sqrt((d**2).sum(-1)).mean()
            scores.append(term1 - 0.5 * term2)
    return float(np.mean(scores))


def variogram_score(targets, samples, p: float = 0.5, normalize: bool = True) -> float:
    scores = []
    for t, s in zip(_as_list(targets), _as_list(samples)):
        if normalize:
            w = np.abs(t).mean(axis=0, keepdims=True) + 1e-8
            t, s = t / w, s / w
        for k in range(t.shape[0]):
            y, x = t[k], s[:, k]
            vy = np.abs(y[:, None] - y[None]) ** p  # [N, N]
            vx = (np.abs(x[:, :, None] - x[:, None, :]) ** p).mean(axis=0)
            n = y.shape[0]
            scores.append(((vy - vx) ** 2).sum() / (n * n))
    return float(np.mean(scores))


def all_metrics(targets, samples) -> dict[str, float]:
    return {
        "crps_sum": crps_sum(targets, samples),
        "crps_marginal": crps_marginal(targets, samples),
        "energy_score": energy_score(targets, samples),
        "variogram_score": variogram_score(targets, samples),
    }
