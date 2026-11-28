"""Datasets and window sampling.

Real data follows the protocol of Rasul et al. (2020) / the V1 thesis: GluonTS ``solar_nips`` and
``electricity_nips`` (hourly, horizon 24, 7 rolling test windows). A synthetic multivariate
generator is included for smoke tests and memory sweeps that need arbitrarily long series.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

GLUONTS_NAMES = {"solar": "solar_nips", "electricity": "electricity_nips"}


@dataclass
class MultivariateSeries:
    name: str
    train: np.ndarray  # [T_train, N]
    test_windows: list[np.ndarray]  # each [T_i, N]; the last `horizon` steps are the target
    horizon: int
    periods: tuple[int, ...] = field(default=(24, 168))

    @property
    def num_series(self) -> int:
        return self.train.shape[1]

    @property
    def num_time_features(self) -> int:
        return 2 * len(self.periods)


def load_gluonts(name: str) -> MultivariateSeries:
    """Load solar_nips / electricity_nips as aligned [T, N] arrays (downloads on first use)."""
    from gluonts.dataset.repository import get_dataset

    ds = get_dataset(GLUONTS_NAMES.get(name, name))
    horizon = int(ds.metadata.prediction_length)
    train = np.stack([np.asarray(e["target"], dtype=np.float32) for e in ds.train], axis=1)
    n = train.shape[1]
    # Test entries are the same series extended window by window; group them by length.
    by_len: dict[int, list[np.ndarray]] = {}
    for e in ds.test:
        t = np.asarray(e["target"], dtype=np.float32)
        by_len.setdefault(len(t), []).append(t)
    windows = []
    for length, items in sorted(by_len.items()):
        if len(items) != n:
            raise ValueError(f"test window of length {length} has {len(items)} series, expected {n}")
        windows.append(np.stack(items, axis=1))
    return MultivariateSeries(name, train, windows, horizon)


def make_synthetic(
    num_series: int = 16,
    length: int = 4000,
    horizon: int = 24,
    num_test_windows: int = 7,
    seed: int = 0,
) -> MultivariateSeries:
    """Positive, seasonal, cross-correlated series driven by a few shared latent factors."""
    rng = np.random.default_rng(seed)
    total = length + horizon * num_test_windows
    t = np.arange(total)
    ar = np.zeros(total)
    eps = rng.normal(size=total)
    for i in range(1, total):
        ar[i] = 0.95 * ar[i - 1] + 0.3 * eps[i]
    factors = np.stack(
        [
            np.sin(2 * np.pi * t / 24 + rng.uniform(0, 2 * np.pi)),
            np.sin(2 * np.pi * t / 168 + rng.uniform(0, 2 * np.pi)),
            ar,
        ],
        axis=1,
    )  # [T, 3]
    loadings = rng.normal(size=(factors.shape[1], num_series))
    x = factors @ loadings + 0.3 * rng.normal(size=(total, num_series))
    x = np.log1p(np.exp(x)).astype(np.float32)  # softplus -> positive like load/production data
    windows = [x[: length + horizon * (i + 1)] for i in range(num_test_windows)]
    return MultivariateSeries("synthetic", x[:length], windows, horizon)


def load_dataset(name: str, **kw) -> MultivariateSeries:
    if name == "synthetic":
        return make_synthetic(**kw)
    return load_gluonts(name)


def time_features(index: torch.Tensor, periods: tuple[int, ...]) -> torch.Tensor:
    """Sin/cos encodings of absolute time index. index: [..., L] -> [..., L, 2 * len(periods)]."""
    feats = []
    for p in periods:
        angle = 2 * torch.pi * index.float() / p
        feats += [torch.sin(angle), torch.cos(angle)]
    return torch.stack(feats, dim=-1)


@dataclass
class Batch:
    past: torch.Tensor  # [B, C, N]
    future: torch.Tensor  # [B, H, N]
    time_feat: torch.Tensor  # [B, C + H, F]

    def to(self, device) -> Batch:
        return Batch(self.past.to(device), self.future.to(device), self.time_feat.to(device))


class WindowSampler:
    """Random training windows of length context + horizon from a [T, N] array."""

    def __init__(self, data: np.ndarray, context: int, horizon: int, periods: tuple[int, ...]):
        if data.shape[0] < context + horizon:
            raise ValueError(f"series length {data.shape[0]} < context + horizon")
        self.data = torch.from_numpy(np.ascontiguousarray(data))
        self.context, self.horizon, self.periods = context, horizon, periods

    def sample(self, batch_size: int, generator: torch.Generator) -> Batch:
        L = self.context + self.horizon
        starts = torch.randint(0, self.data.shape[0] - L + 1, (batch_size,), generator=generator)
        idx = starts[:, None] + torch.arange(L)[None]  # [B, L]
        win = self.data[idx]  # [B, L, N]
        return Batch(win[:, : self.context], win[:, self.context :], time_features(idx, self.periods))


def eval_batch(window: np.ndarray, context: int, horizon: int, periods) -> Batch:
    """The single evaluation example from one rolling test window."""
    T = window.shape[0]
    if T < context + horizon:
        raise ValueError(f"test window length {T} < context + horizon ({context + horizon})")
    w = torch.from_numpy(np.ascontiguousarray(window[T - context - horizon :]))[None]
    idx = torch.arange(T - context - horizon, T)[None]
    return Batch(w[:, :context], w[:, context:], time_features(idx, periods))
