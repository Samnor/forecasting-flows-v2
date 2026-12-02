"""A validation split from the tail of the training series.

The study trained for a fixed 40 epochs and scored the final weights, because the benchmark has
no validation set. Any choice made after looking at a result was therefore made on the 7 test
windows. Here the last ``num_windows * horizon`` training steps are held out as rolling windows
with the same shape as the test protocol, and epochs are chosen on them.
"""

from __future__ import annotations

import numpy as np


def tail_validation(train: np.ndarray, horizon: int,
                    num_windows: int = 7) -> tuple[np.ndarray, list[np.ndarray]]:
    """train [T, N] -> (fit [T - num_windows * horizon, N], validation windows).

    Each window is the series up to its forecast end, so its last ``horizon`` rows are the
    target and everything before is history, as in ``MultivariateSeries.test_windows``. All
    windows start at row 0 of ``train``, so they share its time offset.
    """
    hold = horizon * num_windows
    T = train.shape[0]
    if T <= 2 * hold:
        raise ValueError(f"series length {T} is too short to hold out {hold} steps")
    windows = [train[: T - horizon * (num_windows - 1 - i)] for i in range(num_windows)]
    return train[: T - hold], windows
