"""Whole-horizon, series-token forecaster on global scaling.

The design starts from the study's ``fflows.horizon.HorizonForecaster``: every series is a
token, attention mixes information across series, and each token carries its own H-step path.
That model had no failed run in 10 seeds on either dataset. What changes here:

- **Scaling.** A per-series scale fitted on the training series (``fflows_perf.scaling``), with
  asinh on top, instead of the mean of the last 24 steps. The window's own level is still given
  to the model, as two features, but nothing is divided by it.
- **Inputs.** A week of context (168 steps) per token instead of 24 steps plus two seasonal-lag
  slices. Both lag slices of the study model lie inside that week.
- **Bounded samples.** Samples are clamped in model space to the range each series reached in
  training plus ``clamp_margin``. With asinh, a margin of 1 allows about 2.7x the training
  maximum. The study's whole-horizon model produced occasional huge values through the sinh
  inverse (results §4.6.5).
- **Reproducible sampling.** ``sample`` takes a generator, so validation scores at different
  epochs use the same noise and differ only through the weights.

Objectives (``head``), as in the study:
- ``flow_matching``: the mixer is the velocity field over the whole H x N path (rectified flow).
- ``energy``: the mixer is a generator trained with the energy score of the H x N path.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from fflows.data import Batch

from .scaling import TRANSFORMS, from_model_space, to_model_space

HEADS = ("flow_matching", "energy")
TIME_DIM = 32


def time_embed(t: torch.Tensor, dim: int = TIME_DIM) -> torch.Tensor:
    """Sinusoidal embedding of flow time t in [0, 1]: [...] -> [..., dim]."""
    freqs = torch.exp(torch.arange(dim // 2, device=t.device) * (-math.log(1e3) / (dim // 2)))
    a = t[..., None] * freqs * 2 * math.pi
    return torch.cat([a.sin(), a.cos()], dim=-1)


def energy_score_loss(draws: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """draws [..., m, D], target [..., D] -> mean energy-score estimate.

    The pair term uses the m cyclically shifted pairs (X_j, X_{j+1}), which is unbiased because
    the draws are independent. The small constant keeps the gradient finite at zero distance.
    """
    def norm(d):
        return (d.square().sum(-1) + 1e-8).sqrt()

    t1 = norm(draws - target.unsqueeze(-2)).mean(-1)
    t2 = norm(draws - draws.roll(1, dims=-2)).mean(-1)
    return (t1 - 0.5 * t2).mean()


class JointForecaster(nn.Module):
    def __init__(self, num_series: int, num_time_features: int, horizon: int = 24,
                 head: str = "flow_matching", d_model: int = 128, num_layers: int = 4,
                 num_heads: int = 8, context: int = 168, dropout: float = 0.1,
                 transform: str = "asinh", steps: int = 32, m: int = 4, fm_repeats: int = 2,
                 noise_dim: int = 32, clamp_margin: float | None = 1.0):
        super().__init__()
        if head not in HEADS:
            raise ValueError(f"unknown head {head!r}")
        if transform not in TRANSFORMS:
            raise ValueError(f"unknown transform {transform!r}")
        if context < 2:
            raise ValueError("context must be at least 2")
        self.num_series, self.horizon, self.context = num_series, horizon, context
        self.head, self.transform, self.steps, self.m = head, transform, steps, m
        self.fm_repeats, self.noise_dim, self.clamp_margin = fm_repeats, noise_dim, clamp_margin
        self.past_len = context
        self.feat_proj = nn.Sequential(nn.Linear(context + 2, d_model), nn.SiLU(),
                                       nn.Linear(d_model, d_model))
        self.series_emb = nn.Parameter(0.02 * torch.randn(num_series, d_model))
        self.tf_proj = nn.Linear(horizon * num_time_features, d_model)
        in_dim = horizon + TIME_DIM if head == "flow_matching" else noise_dim
        self.x_proj = nn.Linear(in_dim, d_model)
        layer = nn.TransformerEncoderLayer(d_model, num_heads, 4 * d_model, dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.mixer = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, horizon))
        # Set by set_scaling(); saved with the weights so a checkpoint is self-contained.
        self.register_buffer("scale", torch.ones(num_series))
        self.register_buffer("y_lim", torch.full((num_series,), float("inf")))

    def set_scaling(self, scale, y_lim=None) -> None:
        """scale [N], y_lim [N] from ``fit_scaling``. Call before training."""
        self.scale.copy_(torch.as_tensor(scale, dtype=self.scale.dtype))
        if y_lim is not None:
            self.y_lim.copy_(torch.as_tensor(y_lim, dtype=self.y_lim.dtype))

    # ---- shared pieces -------------------------------------------------------------------
    def _cond(self, batch: Batch) -> torch.Tensor:
        """Per-series conditioning tokens [B, N, d]."""
        P, H = batch.past.shape[1], self.horizon
        y = to_model_space(batch.past[:, P - self.context :], self.scale, self.transform)
        level = torch.stack([y.mean(1), y.std(1)], dim=1)  # the window's own level and spread
        feats = torch.cat([y, level], dim=1).transpose(1, 2)  # [B, N, context + 2]
        tf = batch.time_feat[:, P : P + H].flatten(1)  # [B, H * F], shared by all series
        return self.feat_proj(feats) + self.series_emb + self.tf_proj(tf)[:, None]

    def _mix(self, cond: torch.Tensor, x_in: torch.Tensor) -> torch.Tensor:
        """cond [B', N, d], x_in [B', N, in_dim] -> per-series H-vectors [B', N, H]."""
        return self.out(self.mixer(cond + self.x_proj(x_in)))

    def _velocity(self, cond, xt, t):  # xt [B', N, H], t [B']
        temb = time_embed(t)[:, None].expand(-1, xt.shape[1], -1)
        return self._mix(cond, torch.cat([xt, temb], dim=-1))

    @staticmethod
    def _randn(shape, device, generator=None):
        if generator is None:
            return torch.randn(*shape, device=device)
        return torch.randn(*shape, generator=generator).to(device)  # same noise on any device

    # ---- training / sampling ---------------------------------------------------------------
    def loss(self, batch: Batch) -> torch.Tensor:
        cond = self._cond(batch)
        x1 = to_model_space(batch.future, self.scale, self.transform).transpose(1, 2)  # [B, N, H]
        if self.head == "flow_matching":
            r = self.fm_repeats  # several noise levels per target: cheap extra signal
            cond, x1 = cond.repeat_interleave(r, 0), x1.repeat_interleave(r, 0)
            x0 = torch.randn_like(x1)
            t = torch.rand(x1.shape[0], device=x1.device)
            xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
            return (self._velocity(cond, xt, t) - (x1 - x0)).square().mean()
        B, N = cond.shape[:2]
        eps = torch.randn(B * self.m, N, self.noise_dim, device=cond.device)
        draws = self._mix(cond.repeat_interleave(self.m, 0), eps).reshape(B, self.m, -1)
        return energy_score_loss(draws, x1.reshape(B, -1))

    @torch.no_grad()
    def sample(self, batch: Batch, num_samples: int = 100,
               generator: torch.Generator | None = None) -> torch.Tensor:
        """Sample paths [B, S, H, N] in data units."""
        B, _, N = batch.past.shape
        cond = self._cond(batch).repeat_interleave(num_samples, 0)
        dev = cond.device
        if self.head == "flow_matching":
            x = self._randn((cond.shape[0], N, self.horizon), dev, generator)
            dt = 1.0 / self.steps
            for i in range(self.steps):  # midpoint rule
                t = torch.full((x.shape[0],), i * dt, device=dev)
                v = self._velocity(cond, x, t)
                v = self._velocity(cond, x + 0.5 * dt * v, t + 0.5 * dt)
                x = x + dt * v
        else:
            x = self._mix(cond, self._randn((cond.shape[0], N, self.noise_dim), dev, generator))
        if self.clamp_margin is not None:
            lim = (self.y_lim + self.clamp_margin)[None, :, None]
            x = torch.clamp(x, min=-lim, max=lim)
        y = from_model_space(x.transpose(1, 2), self.scale, self.transform)  # [B*S, H, N]
        return y.reshape(B, num_samples, self.horizon, N)
