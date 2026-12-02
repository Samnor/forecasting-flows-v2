"""Global per-series scaling.

The study models divide each window by the mean |z| of its last 24 steps (GluonTS MeanScaler).
On Electricity a few series sit near zero for a day and then return to normal, which puts them
at ~830x their window scale and makes the autoregressive models explode (results §1). A scale
fitted once on the training series cannot do that. An asinh transform on top compresses what is
left of the heavy tail; it is what made flow matching work on Electricity (results §4.4).
"""

from __future__ import annotations

import numpy as np
import torch

TRANSFORMS = ("asinh", "none")


def fit_scaling(train: np.ndarray, transform: str = "asinh",
                floor: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """train [T, N] -> (scale [N], y_lim [N]).

    ``scale`` is the mean |z| of each series; a series that is all zeros gets the median scale of
    the others (or 1). ``y_lim`` is the largest |value| each series reaches in model space, used
    to bound samples (see ``JointForecaster.sample``).
    """
    if transform not in TRANSFORMS:
        raise ValueError(f"unknown transform {transform!r}")
    s = np.abs(train).mean(axis=0)
    pos = s > floor
    fallback = float(np.median(s[pos])) if pos.any() else 1.0
    scale = np.where(pos, s, fallback).astype(np.float32)
    y = train / scale
    if transform == "asinh":
        y = np.arcsinh(y)
    return scale, np.abs(y).max(axis=0).astype(np.float32)


def to_model_space(z: torch.Tensor, scale: torch.Tensor, transform: str) -> torch.Tensor:
    """z [..., N] in data units -> model space."""
    y = z / scale
    return torch.asinh(y) if transform == "asinh" else y


def from_model_space(y: torch.Tensor, scale: torch.Tensor, transform: str) -> torch.Tensor:
    """Inverse of ``to_model_space``."""
    return (torch.sinh(y) if transform == "asinh" else y) * scale
