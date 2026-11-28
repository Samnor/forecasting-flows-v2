"""Turn per-series marginal quantile forecasts into joint sample paths with a Gaussian copula.

2026 foundation models (TimesFM-3, Timestral, Chronos-2, ...) mostly emit marginal quantiles
per series and step. Joint metrics (CRPS-sum, energy/variogram score) need joint samples, so for
E3 we couple their marginals with a Gaussian copula fitted on the context window. This is the
"FM + copula" baseline the trained flow models must beat.
"""

from __future__ import annotations

import numpy as np
import torch


def fit_correlation(context: np.ndarray, shrinkage: float = 0.1) -> np.ndarray:
    """Cross-series correlation of first differences of the context [C, N], shrunk to identity."""
    d = np.diff(context, axis=0)
    d = (d - d.mean(0)) / (d.std(0) + 1e-8)
    R = (d.T @ d) / max(len(d) - 1, 1)
    np.fill_diagonal(R, 1.0)
    return (1 - shrinkage) * R + shrinkage * np.eye(R.shape[0])


def sample_from_quantiles(quantile_levels: np.ndarray, quantiles: np.ndarray, corr: np.ndarray,
                          num_samples: int = 100, seed: int = 0) -> np.ndarray:
    """quantile_levels [Q] (increasing, in (0, 1)), quantiles [Q, H, N], corr [N, N]
    -> joint samples [S, H, N]. Correlated across series, independent across steps.
    Outside [q_min, q_max] the quantile function is held flat (conservative tails)."""
    rng = np.random.default_rng(seed)
    _, H, N = quantiles.shape
    L = np.linalg.cholesky(corr + 1e-6 * np.eye(N))
    z = rng.standard_normal((num_samples, H, N)) @ L.T
    u = torch.special.ndtr(torch.from_numpy(z)).numpy()  # [S, H, N] uniforms
    qs = np.sort(quantiles, axis=0)  # guard against crossing quantiles
    out = np.empty_like(u)
    for h in range(H):
        for n in range(N):
            out[:, h, n] = np.interp(u[:, h, n], quantile_levels, qs[:, h, n])
    return out


def pit_normal_scores(levels: np.ndarray, quantiles: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Probability-integral transform of observations through a quantile forecast, mapped to
    standard-normal scores. levels [Q], quantiles [Q, H, N], y [H, N] -> [H, N]."""
    qs = np.sort(quantiles, axis=0)
    _, H, N = qs.shape
    u = np.empty((H, N))
    for h in range(H):
        for n in range(N):
            u[h, n] = np.interp(y[h, n], qs[:, h, n], levels, left=levels[0] / 2,
                                right=1 - (1 - levels[-1]) / 2)
    u = np.clip(u, 1e-4, 1 - 1e-4)
    return np.sqrt(2) * torch.special.erfinv(torch.from_numpy(2 * u - 1)).numpy()


def residual_correlation(scores: np.ndarray, shrinkage: float = 0.3) -> np.ndarray:
    """Shrunk correlation of normal scores [M, N] (M backtest residual vectors)."""
    z = (scores - scores.mean(0)) / (scores.std(0) + 1e-8)
    R = (z.T @ z) / max(len(z) - 1, 1)
    np.fill_diagonal(R, 1.0)
    return (1 - shrinkage) * R + shrinkage * np.eye(R.shape[0])
