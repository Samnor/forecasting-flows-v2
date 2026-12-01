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
    train_offset: int = 0  # absolute time index (e.g. hours since epoch) of train[0]
    test_offsets: list[int] | None = None  # same for each test window's row 0

    @property
    def num_series(self) -> int:
        return self.train.shape[1]

    @property
    def num_time_features(self) -> int:
        return 2 * len(self.periods)

    def test_offset(self, i: int) -> int:
        return 0 if self.test_offsets is None else self.test_offsets[i]


def _align_by_end(entries) -> tuple[np.ndarray, int]:
    """Right-align series that share an end time; left-pad shorter ones with zeros
    (as GluonTS' MultivariateGrouper does). Returns ([T, N], ordinal of row 0)."""
    targets = [np.asarray(e["target"], dtype=np.float32) for e in entries]
    starts = [e["start"].ordinal for e in entries]
    ends = {s + len(t) for s, t in zip(starts, targets)}
    if len(ends) != 1:
        raise ValueError(f"series do not share an end time: {sorted(ends)[:5]}")
    T = max(len(t) for t in targets)
    out = np.zeros((T, len(targets)), dtype=np.float32)
    for j, t in enumerate(targets):
        out[T - len(t) :, j] = t
    return out, ends.pop() - T


def load_gluonts(name: str) -> MultivariateSeries:
    """Load solar_nips / electricity_nips as aligned [T, N] arrays (downloads on first use)."""
    from gluonts.dataset.repository import get_dataset

    ds = get_dataset(GLUONTS_NAMES.get(name, name))
    horizon = int(ds.metadata.prediction_length)
    train_entries = list(ds.train)
    train, train_offset = _align_by_end(train_entries)
    n = train.shape[1]
    # Test entries are the series extended window by window; group them by end time.
    by_end: dict[int, list] = {}
    for e in ds.test:
        by_end.setdefault(e["start"].ordinal + len(e["target"]), []).append(e)
    windows, offsets = [], []
    for end, items in sorted(by_end.items()):
        if len(items) != n:
            raise ValueError(f"test window ending at {end} has {len(items)} series, expected {n}")
        w, off = _align_by_end(items)
        windows.append(w)
        offsets.append(off)
    return MultivariateSeries(name, train, windows, horizon, train_offset=train_offset,
                              test_offsets=offsets)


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
    past: torch.Tensor  # [B, P, N]   P = context + max(lags): history incl. lag look-back
    future: torch.Tensor  # [B, H, N]
    time_feat: torch.Tensor  # [B, P + H, F]
    extra: torch.Tensor | None = None  # [B, Q, H, N]: e.g. cached Chronos-2 quantiles (E4)

    def to(self, device) -> Batch:
        return Batch(self.past.to(device), self.future.to(device), self.time_feat.to(device),
                     None if self.extra is None else self.extra.to(device))


class WindowSampler:
    """Random training windows of length past_len + horizon from a [T, N] array."""

    def __init__(self, data: np.ndarray, past_len: int, horizon: int, periods: tuple[int, ...],
                 offset: int = 0):
        if data.shape[0] < past_len + horizon:
            raise ValueError(f"series length {data.shape[0]} < past_len + horizon")
        self.data = torch.from_numpy(np.ascontiguousarray(data))
        self.past_len, self.horizon, self.periods, self.offset = past_len, horizon, periods, offset

    def sample(self, batch_size: int, generator: torch.Generator) -> Batch:
        L = self.past_len + self.horizon
        starts = torch.randint(0, self.data.shape[0] - L + 1, (batch_size,), generator=generator)
        idx = starts[:, None] + torch.arange(L)[None]  # [B, L]
        win = self.data[idx]  # [B, L, N]
        return Batch(win[:, : self.past_len], win[:, self.past_len :],
                     time_features(idx + self.offset, self.periods))


class CachedOriginSampler(WindowSampler):
    """Training windows that end their history at origins with precomputed per-window inputs
    ``extra`` [M, Q, H, N] (``scripts/cache_chronos.py``). Origins with less than ``past_len``
    history are dropped."""

    def __init__(self, data: np.ndarray, past_len: int, horizon: int, periods: tuple[int, ...],
                 origins: np.ndarray, extra: np.ndarray, offset: int = 0):
        super().__init__(data, past_len, horizon, periods, offset)
        keep = (origins >= past_len) & (origins + horizon <= data.shape[0])
        if not keep.any():
            raise ValueError("no cached origin has enough history")
        self.origins = torch.from_numpy(np.asarray(origins)[keep]).long()
        self.extra = torch.from_numpy(np.ascontiguousarray(extra[keep]))

    def sample(self, batch_size: int, generator: torch.Generator) -> Batch:
        k = torch.randint(0, len(self.origins), (batch_size,), generator=generator)
        idx = self.origins[k][:, None] - self.past_len + torch.arange(self.past_len + self.horizon)[None]
        win = self.data[idx]
        return Batch(win[:, : self.past_len], win[:, self.past_len :],
                     time_features(idx + self.offset, self.periods), self.extra[k])


def eval_batch(window: np.ndarray, past_len: int, horizon: int, periods, offset: int = 0,
               extra: np.ndarray | None = None) -> Batch:
    """The single evaluation example from one rolling test window."""
    T = window.shape[0]
    if T < past_len + horizon:
        raise ValueError(f"test window length {T} < past_len + horizon ({past_len + horizon})")
    w = torch.from_numpy(np.ascontiguousarray(window[T - past_len - horizon :]))[None]
    idx = torch.arange(T - past_len - horizon, T)[None] + offset
    ex = None if extra is None else torch.from_numpy(np.ascontiguousarray(extra))[None]
    return Batch(w[:, :past_len], w[:, past_len:], time_features(idx, periods), ex)
