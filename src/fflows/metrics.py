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


def _normalized(targets, samples, scales):
    """Divide each series by a per-window scale [N] (e.g. mean |history|) so that large series
    don't dominate the multivariate scores. Zero / missing scales fall back to 1."""
    targets, samples = _as_list(targets), _as_list(samples)
    if scales is None:
        return targets, samples
    out_t, out_s = [], []
    for t, s, w in zip(targets, samples, _as_list(scales)):
        w = np.where(np.asarray(w) > 0, w, 1.0)
        out_t.append(t / w)
        out_s.append(s / w)
    return out_t, out_s


def _energy_steps(t: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Energy score of the N-vector at each time step: t [T, N], s [S, T, N] -> [T]."""
    out = []
    for k in range(t.shape[0]):
        x, y = s[:, k], t[k]  # [S, N], [N]
        term1 = np.linalg.norm(x - y[None], axis=-1).mean()
        d = x[:, None] - x[None]  # [S, S, N]
        term2 = np.sqrt((d**2).sum(-1)).mean()
        out.append(term1 - 0.5 * term2)
    return np.asarray(out)


def _variogram_steps(t: np.ndarray, s: np.ndarray, p: float = 0.5) -> np.ndarray:
    """Variogram score across series at each time step: t [T, N], s [S, T, N] -> [T]."""
    out = []
    for k in range(t.shape[0]):
        y, x = t[k], s[:, k]
        vy = np.abs(y[:, None] - y[None]) ** p  # [N, N]
        vx = (np.abs(x[:, :, None] - x[:, None, :]) ** p).mean(axis=0)
        n = y.shape[0]
        out.append(((vy - vx) ** 2).sum() / (n * n))
    return np.asarray(out)


def energy_score(targets, samples, scales=None) -> float:
    """Mean over windows and time steps of the energy score of the N-vector."""
    return float(np.mean(np.concatenate([_energy_steps(t, s)
                                         for t, s in zip(*_normalized(targets, samples, scales))])))


def variogram_score(targets, samples, scales=None, p: float = 0.5) -> float:
    return float(np.mean(np.concatenate([_variogram_steps(t, s, p)
                                         for t, s in zip(*_normalized(targets, samples, scales))])))


def all_metrics(targets, samples, scales=None) -> dict[str, float]:
    """``scales``: per-window [N] arrays used to normalise the energy / variogram scores."""
    return {
        "crps_sum": crps_sum(targets, samples),
        "crps_marginal": crps_marginal(targets, samples),
        "energy_score": energy_score(targets, samples, scales),
        "variogram_score": variogram_score(targets, samples, scales),
    }


def per_window_scores(targets, samples, scales=None) -> list[dict]:
    """The pieces of ``all_metrics`` for each test window, so windows can be paired and
    resampled later. CRPS terms are kept as (per-quantile loss, |target| sum) because CRPS-sum
    is a ratio aggregated over windows; energy and variogram scores are kept per time step.
    ``aggregate_windows`` recombines them into exactly ``all_metrics``."""
    targets, samples = _as_list(targets), _as_list(samples)
    norm_t, norm_s = _normalized(targets, samples, scales)
    out = []
    for t, s, nt, ns in zip(targets, samples, norm_t, norm_s):
        q_sum, d_sum = _wql_terms(t.sum(-1), s.sum(-1))
        q_mar, d_mar = _wql_terms(t.reshape(-1), s.reshape(s.shape[0], -1))
        out.append({
            "crps_sum": float(np.mean(q_sum / d_sum)),
            "crps_sum_ql": q_sum.tolist(), "crps_sum_den": float(d_sum),
            "crps_marginal_ql": q_mar.tolist(), "crps_marginal_den": float(d_mar),
            "energy_steps": _energy_steps(nt, ns).tolist(),
            "variogram_steps": _variogram_steps(nt, ns).tolist(),
        })
    return out


def aggregate_windows(windows: list[dict]) -> dict[str, float]:
    """Recombine ``per_window_scores`` (all of them, or a resample) into the headline metrics."""
    def crps(key):
        num = np.sum([w[f"{key}_ql"] for w in windows], axis=0)
        return float(np.mean(num / sum(w[f"{key}_den"] for w in windows)))

    return {
        "crps_sum": crps("crps_sum"),
        "crps_marginal": crps("crps_marginal"),
        "energy_score": float(np.mean(np.concatenate([w["energy_steps"] for w in windows]))),
        "variogram_score": float(np.mean(np.concatenate([w["variogram_steps"] for w in windows]))),
    }


def history_scales(window: np.ndarray, horizon: int) -> np.ndarray:
    """Mean |value| of each series over the observed part of a test window."""
    return np.abs(window[:-horizon]).mean(axis=0)
