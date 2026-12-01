"""E3: zero-shot 2026 foundation models on the V1 test windows, scored with the same metrics.

Each adapter returns marginal quantiles [Q, H, N] for one test window; fflows.copula turns them
into joint samples so CRPS-sum / energy / variogram scores are comparable with the flow models.

STATUS: Chronos-2 (univariate and multivariate-group modes) and seasonal naive work.
TimesFM-3 / Timestral adapters are TODO (check each package's current inference API).

Contamination warning: Electricity and Solar (or close variants) are in several FM pretraining
corpora (e.g. Chronos-2 trained on part of GIFT-Eval's training data). Report this next to
every FM number; see docs/research-plan.md, E3.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fflows.copula import (
    fit_correlation,
    pit_normal_scores,
    residual_correlation,
    sample_from_quantiles,
)
from fflows.data import load_dataset
from fflows.metrics import METRICS_VERSION, aggregate_windows, history_scales, per_window_scores

_CACHE: dict = {}


def _chronos2(context: np.ndarray, horizon: int, levels: np.ndarray, multivariate: bool):
    """amazon/chronos-2 via `chronos-forecasting>=2`. Univariate mode forecasts each series alone;
    multivariate mode passes all N series as one group so group attention shares information
    across them. Returns quantiles [Q, H, N]."""
    import torch
    from chronos import Chronos2Pipeline

    if "chronos2" not in _CACHE:
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        _CACHE["chronos2"] = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=dev)
    pipe = _CACHE["chronos2"]
    x = torch.tensor(context.T, dtype=torch.float32)  # [N, C]
    inputs = x[None] if multivariate else x[:, None]  # (1, N, C) or (N, 1, C)
    q, _ = pipe.predict_quantiles(inputs, prediction_length=horizon,
                                  quantile_levels=[float(l) for l in levels])
    q = torch.cat([t for t in q], dim=0) if not multivariate else q[0]  # [N, H, Q]
    return q.permute(2, 1, 0).float().cpu().numpy()


def chronos2(context, horizon, levels):
    return _chronos2(context, horizon, levels, multivariate=False)


def chronos2_mv(context, horizon, levels):
    return _chronos2(context, horizon, levels, multivariate=True)


def timesfm3(context: np.ndarray, horizon: int, levels: np.ndarray) -> np.ndarray:
    """google/timesfm-3.0-pytorch. Multivariate mode alternates temporal and variate attention;
    outputs 9 quantiles (0.1..0.9), so the copula tails are clamped at those levels."""
    raise NotImplementedError("TODO: wire up TimesFM-3 (HF google/timesfm-3.0-pytorch)")


def timestral(context: np.ndarray, horizon: int, levels: np.ndarray) -> np.ndarray:
    """mistralai/timestral (5M-209M). 21 quantiles 0.01..0.99, variate attention every 4th block."""
    raise NotImplementedError("TODO: wire up Timestral (HF mistralai/timestral collection)")


def seasonal_naive(context: np.ndarray, horizon: int, levels: np.ndarray, period: int = 24):
    """Reference baseline that runs today: seasonal naive + empirical residual quantiles."""
    resid = context[period:] - context[:-period]
    base = np.stack([context[-period + (h % period)] for h in range(horizon)])  # [H, N]
    q = np.quantile(resid, levels, axis=0)  # [Q, N]
    return np.clip(base[None] + q[:, None], 0, None)


MODELS = {"chronos2": chronos2, "chronos2_mv": chronos2_mv, "timesfm3": timesfm3,
          "timestral": timestral, "seasonal_naive": seasonal_naive}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="synthetic")
    p.add_argument("--models", nargs="+", default=["seasonal_naive"])
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--num-samples", type=int, default=100)
    p.add_argument("--copula-context", type=int, default=168, help="steps used to fit the copula")
    p.add_argument("--copula", choices=["gaussian", "residual", "independent"], default="gaussian")
    p.add_argument("--backtest", type=int, default=14, help="backtest days for --copula residual")
    p.add_argument("--shrinkage", type=float, default=0.3)
    p.add_argument("--out", default="results/e3_zero_shot.json")
    p.add_argument("--seeds", type=int, default=1, help="copula sampling seeds")
    p.add_argument("--runs-dir", help="also write runs/<...>/{results.json,forecasts.npz} per seed "
                                      "(metrics v2, per-window scores) for scripts/compare.py")
    a = p.parse_args()
    ds = load_dataset(a.dataset)
    levels = np.array([0.01, *(np.arange(1, 20) / 20.0), 0.99])
    scales = [history_scales(w, ds.horizon) for w in ds.test_windows]
    results = {}
    for name in a.models:
        t0 = time.perf_counter()
        try:  # marginals and copula correlation once per window; samples once per seed
            qs, corrs, targets = [], [], []
            for w in ds.test_windows:
                ctx, fut = w[-a.context - ds.horizon : -ds.horizon], w[-ds.horizon :]
                qs.append(np.clip(MODELS[name](ctx, ds.horizon, levels), 0, None))  # data >= 0
                if a.copula == "gaussian":
                    corrs.append(fit_correlation(ctx[-a.copula_context :]))
                elif a.copula == "residual":  # correlation of the model's own backtest errors
                    scores = []
                    for k in range(1, a.backtest + 1):
                        end = len(w) - ds.horizon - k * ds.horizon
                        bq = MODELS[name](w[end - a.context : end], ds.horizon, levels)
                        scores.append(pit_normal_scores(levels, bq, w[end : end + ds.horizon]))
                    corrs.append(residual_correlation(np.concatenate(scores), a.shrinkage))
                else:
                    corrs.append(np.eye(ctx.shape[1]))
                targets.append(fut)
        except NotImplementedError as e:
            results[name] = {"error": str(e)}
            print(name, results[name], flush=True)
            continue
        seconds = time.perf_counter() - t0
        for seed in range(a.seeds):
            # seed 0 reproduces the earlier single-seed numbers (window i used seed i)
            samples = [sample_from_quantiles(levels, q, c, a.num_samples, seed * 1000 + i)
                       for i, (q, c) in enumerate(zip(qs, corrs))]
            pw = per_window_scores(targets, samples, scales)
            metrics = aggregate_windows(pw)
            if seed == 0:
                results[name] = {**metrics, "seconds": seconds}
            if a.runs_dir:
                tag = f"{name}_{a.copula}"
                d = Path(a.runs_dir) / f"{a.dataset}_{tag}_s{seed}"
                d.mkdir(parents=True, exist_ok=True)
                cfg = {"dataset": a.dataset, "backbone": "zero_shot", "head": a.copula, "tag": tag,
                       "seed": seed, "context": a.context, "num_samples": a.num_samples}
                (d / "results.json").write_text(json.dumps(
                    {"config": cfg, "metrics": metrics, "metrics_version": METRICS_VERSION,
                     "per_window": pw, "failed": False, "seconds": seconds}, indent=1, default=float))
                np.savez_compressed(d / "forecasts.npz", samples=np.stack(samples).astype(np.float32),
                                    targets=np.stack(targets).astype(np.float32),
                                    scales=np.stack(scales).astype(np.float32))
        print(name, results[name], flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
