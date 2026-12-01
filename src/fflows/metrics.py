"""Probabilistic forecast metrics.

- ``crps_sum``: the headline metric of Rasul et al. (2020) and V1. Matches GluonTS'
  ``m_sum_mean_wQuantileLoss``: sum the N series, then quantile-approximated CRPS normalised by
  sum |target|, aggregated over all test windows. Known to discriminate poorly (it can't see
  cross-series structure that cancels in the sum), so V2 reports it for comparability only.
- ``crps_marginal``: the same weighted quantile loss over all series individually.
- ``energy_score`` and ``variogram_score``: proper multivariate scores of the N-vector at each
  time step, i.e. dependence *across series* only.
- ``energy_score_path`` and ``variogram_temporal``: dependence *across time* too. The first scores
  the whole H x N path; the second is the variogram score over the H x H step pairs of each
  series.
- ``coverage_*``: empirical coverage of central 50% / 90% intervals, per cell (marginal) and for
  the across-series sum; per-window PIT histograms are kept in ``per_window_scores``.

Metrics version 2 (from 1 Dec 2026): the energy scores use the unbiased estimator of
E||X - X'|| (pairs i != j, divided by S(S - 1)). Version 1 averaged over all S^2 pairs including
the zero diagonal, which lowers term 2 by a factor (S - 1) / S (1% at S = 100).

Shapes: target [T, N], samples [S, T, N] (numpy). Lists = several test windows.
"""

from __future__ import annotations

import numpy as np

QUANTILES = np.arange(1, 20) / 20.0
METRICS_VERSION = 2
PIT_BINS = 10
COVERAGE_LEVELS = (0.5, 0.9)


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


def _energy(x: np.ndarray, y: np.ndarray, unbiased: bool = True) -> float:
    """Energy score of samples x [S, D] for the observation y [D]."""
    x, y = x.astype(np.float64), y.astype(np.float64)
    term1 = np.linalg.norm(x - y[None], axis=-1).mean()
    S = x.shape[0]
    # exact pairwise distances, one row at a time (memory O(S * D); the Gram-matrix shortcut
    # leaves ~1e-8 of rounding error at a point mass)
    pair_sum = sum(np.linalg.norm(x[i + 1 :] - x[i], axis=-1).sum() for i in range(S - 1))
    term2 = 2 * pair_sum / (S * (S - 1) if unbiased else S * S)
    return float(term1 - 0.5 * term2)


def _energy_steps(t: np.ndarray, s: np.ndarray, unbiased: bool = True) -> np.ndarray:
    """Energy score of the N-vector at each time step: t [T, N], s [S, T, N] -> [T]."""
    return np.asarray([_energy(s[:, k], t[k], unbiased) for k in range(t.shape[0])])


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


def _variogram_temporal(t: np.ndarray, s: np.ndarray, p: float = 0.5) -> float:
    """Variogram score over the H x H step pairs of each series, averaged over series."""
    vy = np.abs(t[:, None] - t[None]) ** p  # [H, H, N]
    vx = (np.abs(s[:, :, None] - s[:, None]) ** p).mean(axis=0)  # [H, H, N]
    H = t.shape[0]
    return float(((vy - vx) ** 2).sum(axis=(0, 1)).mean() / (H * H))


def _pit(target: np.ndarray, samples: np.ndarray, rng) -> np.ndarray:
    """Randomised PIT of target [M] under samples [S, M]; ties (e.g. Solar's exact zeros) are
    spread uniformly, so a calibrated forecast gives uniform PIT values."""
    less = (samples < target[None]).sum(0)
    eq = (samples == target[None]).sum(0)
    return (less + rng.uniform(size=less.shape) * (eq + 1)) / (samples.shape[0] + 1)


def _coverage(target: np.ndarray, samples: np.ndarray) -> dict[str, int]:
    out = {}
    for lv in COVERAGE_LEVELS:
        lo, hi = np.quantile(samples, [(1 - lv) / 2, (1 + lv) / 2], axis=0)
        out[f"{round(lv * 100)}"] = int(((target >= lo) & (target <= hi)).sum())
    return out


def energy_score(targets, samples, scales=None, unbiased: bool = True) -> float:
    """Mean over windows and time steps of the energy score of the N-vector."""
    return float(np.mean(np.concatenate([_energy_steps(t, s, unbiased)
                                         for t, s in zip(*_normalized(targets, samples, scales))])))


def energy_score_path(targets, samples, scales=None, unbiased: bool = True) -> float:
    """Mean over windows of the energy score of the whole H x N path."""
    return float(np.mean([_energy(s.reshape(s.shape[0], -1), t.reshape(-1), unbiased)
                          for t, s in zip(*_normalized(targets, samples, scales))]))


def variogram_temporal(targets, samples, scales=None, p: float = 0.5) -> float:
    return float(np.mean([_variogram_temporal(t, s, p)
                          for t, s in zip(*_normalized(targets, samples, scales))]))


def variogram_score(targets, samples, scales=None, p: float = 0.5) -> float:
    return float(np.mean(np.concatenate([_variogram_steps(t, s, p)
                                         for t, s in zip(*_normalized(targets, samples, scales))])))


def all_metrics(targets, samples, scales=None) -> dict[str, float]:
    """All headline metrics. ``scales``: per-window [N] arrays used to normalise the energy and
    variogram scores (see ``history_scales``)."""
    return aggregate_windows(per_window_scores(targets, samples, scales))


def per_window_scores(targets, samples, scales=None, seed: int = 0) -> list[dict]:
    """The pieces of ``all_metrics`` for each test window, so windows can be paired and
    resampled later. CRPS terms are kept as (per-quantile loss, |target| sum) because CRPS-sum
    is a ratio aggregated over windows; energy and variogram scores are kept per time step.
    ``aggregate_windows`` recombines them into exactly ``all_metrics``."""
    targets, samples = _as_list(targets), _as_list(samples)
    norm_t, norm_s = _normalized(targets, samples, scales)
    rng = np.random.default_rng(seed)  # randomised PIT, reproducible
    edges = np.linspace(0, 1, PIT_BINS + 1)
    out = []
    for t, s, nt, ns in zip(targets, samples, norm_t, norm_s):
        q_sum, d_sum = _wql_terms(t.sum(-1), s.sum(-1))
        q_mar, d_mar = _wql_terms(t.reshape(-1), s.reshape(s.shape[0], -1))
        flat_t, flat_s = t.reshape(-1), s.reshape(s.shape[0], -1)
        out.append({
            "crps_sum": float(np.mean(q_sum / d_sum)),
            "crps_sum_ql": q_sum.tolist(), "crps_sum_den": float(d_sum),
            "crps_marginal_ql": q_mar.tolist(), "crps_marginal_den": float(d_mar),
            "energy_steps": _energy_steps(nt, ns).tolist(),
            "energy_path": _energy(ns.reshape(ns.shape[0], -1), nt.reshape(-1)),
            "variogram_steps": _variogram_steps(nt, ns).tolist(),
            "variogram_p1_steps": _variogram_steps(nt, ns, p=1.0).tolist(),
            "variogram_temporal": _variogram_temporal(nt, ns),
            "pit_marginal_hist": np.histogram(_pit(flat_t, flat_s, rng), edges)[0].tolist(),
            "pit_sum_hist": np.histogram(_pit(t.sum(-1), s.sum(-1), rng), edges)[0].tolist(),
            "cover_marginal": _coverage(flat_t, flat_s), "n_marginal": int(flat_t.size),
            "cover_sum": _coverage(t.sum(-1), s.sum(-1)), "n_sum": int(t.shape[0]),
        })
    return out


def aggregate_windows(windows: list[dict]) -> dict[str, float]:
    """Recombine ``per_window_scores`` (all of them, or a resample) into the headline metrics."""
    def crps(key):
        num = np.sum([w[f"{key}_ql"] for w in windows], axis=0)
        return float(np.mean(num / sum(w[f"{key}_den"] for w in windows)))

    def steps(key):
        return float(np.mean(np.concatenate([w[key] for w in windows])))

    out = {
        "crps_sum": crps("crps_sum"),
        "crps_marginal": crps("crps_marginal"),
        "energy_score": steps("energy_steps"),
        "variogram_score": steps("variogram_steps"),
    }
    if "energy_path" not in windows[0]:  # per-window scores written with metrics version 1
        return out
    out |= {
        "energy_score_path": float(np.mean([w["energy_path"] for w in windows])),
        "variogram_score_p1": steps("variogram_p1_steps"),
        "variogram_temporal": float(np.mean([w["variogram_temporal"] for w in windows])),
    }
    for kind in ("marginal", "sum"):
        n = sum(w[f"n_{kind}"] for w in windows)
        for lv in windows[0][f"cover_{kind}"]:
            out[f"coverage_{kind}_{lv}"] = sum(w[f"cover_{kind}"][lv] for w in windows) / n
    return out


def pit_histograms(windows: list[dict]) -> dict[str, list[float]]:
    """Pooled PIT histograms (fractions per bin; uniform = 1 / PIT_BINS) from per-window scores."""
    return {k: (np.sum([w[f"pit_{k}_hist"] for w in windows], 0)
                / np.sum([w[f"pit_{k}_hist"] for w in windows])).tolist()
            for k in ("marginal", "sum")}


def history_scales(window: np.ndarray, horizon: int) -> np.ndarray:
    """Mean |value| of each series over the observed part of a test window."""
    return np.abs(window[:-horizon]).mean(axis=0)
