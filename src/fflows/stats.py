"""Statistics for comparing models across seeds and test windows (improvements review §2.2).

All scores are lower-is-better. ``a`` and ``b`` are per-seed values of one metric for models A
and B; per-window functions take, for each seed, the list of per-window score dicts written by
``fflows.metrics.per_window_scores`` (``results.json["per_window"]``).

- ``permutation_test``: exact (or Monte Carlo) permutation test on the difference of seed means.
  Exact at 10 vs 10 seeds (184,756 splits); unlike percentile bootstraps it does not under-cover
  at small n.
- ``paired_permutation_test``: exact sign-flip test on per-seed differences, for two versions of
  the same runs (e.g. with and without post-processing).
- ``holm``: Holm step-down adjustment of a family of p-values.
- ``tost``: equivalence test (two one-sided permutation tests) for |mean A - mean B| < margin.
- ``boot_diff``: percentile bootstrap CI of the difference of seed means.
- ``window_paired_bootstrap``: two-way bootstrap that resamples test windows once, shared by both
  models (pairing), and seeds independently within each model.
- ``mde``: the difference detectable with 80% power at alpha = 0.05 (normal approximation).
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from .metrics import aggregate_windows


def _perm_diffs(a: np.ndarray, b: np.ndarray, max_exact: int, n_mc: int, seed: int):
    pooled = np.concatenate([a, b])
    n, k = len(pooled), len(a)
    total = pooled.sum()
    if math.comb(n, k) <= max_exact:
        idx = np.array(list(itertools.combinations(range(n), k)))
    else:
        rng = np.random.default_rng(seed)
        idx = np.argsort(rng.random((n_mc, n)), axis=1)[:, :k]
    sa = pooled[idx].sum(1)
    return sa / k - (total - sa) / (n - k)


def permutation_test(a, b, alternative: str = "two-sided", max_exact: int = 300_000,
                     n_mc: int = 200_000, seed: int = 0) -> float:
    """p-value for mean(a) - mean(b). alternative: 'two-sided', 'less' (A lower = better) or
    'greater'. Ties with the observed statistic count as at least as extreme."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = a.mean() - b.mean()
    d = _perm_diffs(a, b, max_exact, n_mc, seed)
    eps = 1e-12 * max(1.0, abs(obs))
    if alternative == "less":
        return float(np.mean(d <= obs + eps))
    if alternative == "greater":
        return float(np.mean(d >= obs - eps))
    return float(np.mean(np.abs(d) >= abs(obs) - eps))


def paired_permutation_test(a, b, max_exact: int = 20, n_mc: int = 200_000, seed: int = 0) -> float:
    """Two-sided p-value for mean(a - b) = 0, where a[i] and b[i] come from the same seed.
    Exact over all 2^n sign flips for n <= max_exact."""
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    if n <= max_exact:
        signs = 1 - 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1)
    else:
        signs = np.random.default_rng(seed).choice([-1, 1], (n_mc, n))
    stats = np.abs((signs * d).mean(1))
    obs = abs(d.mean())
    return float(np.mean(stats >= obs - 1e-12 * max(1.0, obs)))


def holm(pvals) -> list[float]:
    """Holm-adjusted p-values, in the input order."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def tost(a, b, margin: float, **kw) -> float:
    """Equivalence p-value for H0: |mean(a) - mean(b)| >= margin (location-shift permutation
    TOST). Small p means the two models are equivalent within the margin."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    p_low = permutation_test(a, b - margin, alternative="greater", **kw)  # H0: diff <= -margin
    p_high = permutation_test(a, b + margin, alternative="less", **kw)  # H0: diff >= +margin
    return max(p_low, p_high)


def boot_diff(a, b, reps: int = 20_000, seed: int = 0, level: float = 0.95):
    """(diff of means, CI low, CI high, P(A better = lower)) from a percentile bootstrap."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    d = (a[rng.integers(0, len(a), (reps, len(a)))].mean(1)
         - b[rng.integers(0, len(b), (reps, len(b)))].mean(1))
    lo, hi = np.percentile(d, [50 * (1 - level), 50 * (1 + level)])
    return float(a.mean() - b.mean()), float(lo), float(hi), float(np.mean(d < 0))


def iqm(x) -> float:
    """Interquartile mean: the mean of the middle 50% (Agarwal et al. 2021)."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(x[lo:hi].mean())


def mde(a, b, alpha_z: float = 1.959964, power_z: float = 0.841621) -> float:
    """Smallest true difference detectable with 80% power at two-sided alpha = 0.05."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float((alpha_z + power_z) * math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))


def _seed_window_metric(run: list[dict], widx, metric: str) -> float:
    return aggregate_windows([run[w] for w in widx])[metric]


def window_paired_bootstrap(runs_a: list[list[dict]], runs_b: list[list[dict]], metric: str,
                            reps: int = 2000, seed: int = 0, level: float = 0.95,
                            paired_seeds: bool = False):
    """Two-way bootstrap of mean(A) - mean(B): each replicate draws one resample of test windows,
    used for both models, and resamples seeds within each model. With ``paired_seeds`` (two
    versions of the same runs, in the same seed order) one seed resample is shared too.
    Returns (diff, CI low, CI high, P(A better), windows A wins, number of windows)."""
    W = len(runs_a[0])
    rng = np.random.default_rng(seed)
    full = range(W)
    diff = (np.mean([_seed_window_metric(r, full, metric) for r in runs_a])
            - np.mean([_seed_window_metric(r, full, metric) for r in runs_b]))
    d = np.empty(reps)
    for i in range(reps):
        widx = rng.integers(0, W, W)
        sa = rng.integers(0, len(runs_a), len(runs_a))
        sb = sa if paired_seeds else rng.integers(0, len(runs_b), len(runs_b))
        d[i] = (np.mean([_seed_window_metric(runs_a[j], widx, metric) for j in sa])
                - np.mean([_seed_window_metric(runs_b[j], widx, metric) for j in sb]))
    lo, hi = np.percentile(d, [50 * (1 - level), 50 * (1 + level)])
    per_w_a = [np.mean([_seed_window_metric(r, [w], metric) for r in runs_a]) for w in full]
    per_w_b = [np.mean([_seed_window_metric(r, [w], metric) for r in runs_b]) for w in full]
    won = int(sum(x < y for x, y in zip(per_w_a, per_w_b)))
    return float(diff), float(lo), float(hi), float(np.mean(d < 0)), won, W
