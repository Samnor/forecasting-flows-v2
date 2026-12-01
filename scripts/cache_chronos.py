"""Cache Chronos-2 quantile forecasts for training origins and test windows (E4 inputs).

    python scripts/cache_chronos.py --dataset electricity

Chronos-2 (`amazon/chronos-2`, univariate mode: each series alone, so all cross-series
dependence is left to the model trained on top) forecasts the next ``horizon`` steps from the
last ``--context`` steps at
- every ``--stride``-th hour of the training range, aligned so that the hour of day of the test
  origins is included (the test windows all start at the same hour), and
- the origin of each test window.
Only data before an origin is used for its forecast. Output: ``data/chronos2/<dataset>_c<C>.npz``
with ``levels`` [Q], ``train_origins`` [M] (row index into ``ds.train`` where the forecast
starts), ``train_q`` [M, Q, H, N] and ``test_q`` [W, Q, H, N], in the data's original units.

Chronos-2's pretraining corpus includes these datasets (results §4.1), so its forecasts for
training windows may be better than for genuinely unseen data.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from fflows.data import load_dataset

LEVELS = (0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98)


def forecast(pipe, contexts: list[np.ndarray], horizon: int, levels) -> np.ndarray:
    """contexts: list of [C, N] -> quantiles [len, Q, H, N]."""
    N = contexts[0].shape[1]
    x = torch.cat([torch.tensor(c.T, dtype=torch.float32)[:, None] for c in contexts], 0)
    q, _ = pipe.predict_quantiles(x, prediction_length=horizon, quantile_levels=list(levels),
                                  batch_size=1024)
    q = torch.cat(list(q), 0).float().cpu().numpy()  # [len * N, H, Q]
    return q.reshape(len(contexts), N, horizon, len(levels)).transpose(0, 3, 2, 1)


def main():
    from chronos import Chronos2Pipeline

    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--chunk", type=int, default=16, help="origins per Chronos-2 call")
    p.add_argument("--out-dir", default="data/chronos2")
    a = p.parse_args()
    ds = load_dataset(a.dataset)
    H, T = ds.horizon, ds.train.shape[0]
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=dev)
    first = a.context + (T - a.context) % a.stride
    origins = np.arange(first, T - H + 1, a.stride)
    assert all((T - o) % a.stride == 0 for o in origins)
    train_q = np.empty((len(origins), len(LEVELS), H, ds.num_series), dtype=np.float32)
    t0 = time.perf_counter()
    for i in range(0, len(origins), a.chunk):
        chunk = origins[i : i + a.chunk]
        train_q[i : i + len(chunk)] = forecast(pipe, [ds.train[o - a.context : o] for o in chunk], H, LEVELS)
        if (i // a.chunk) % 20 == 0:
            print(f"{i + len(chunk)}/{len(origins)} origins, {time.perf_counter() - t0:.0f}s", flush=True)
    test_q = forecast(pipe, [w[-H - a.context : -H] for w in ds.test_windows], H, LEVELS)
    out = Path(a.out_dir) / f"{a.dataset}_c{a.context}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, levels=np.array(LEVELS), train_origins=origins, train_q=train_q, test_q=test_q,
             context=a.context)
    print(f"wrote {out}: {len(origins)} train origins, {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
