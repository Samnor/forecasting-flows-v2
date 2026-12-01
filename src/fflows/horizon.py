"""Whole-horizon, series-token forecaster: generates the full H x N future in one go.

Two failure modes of the per-step models motivate it (docs/results-2026-11.md §4):
- autoregressive sampling compounds errors over the horizon (Electricity explosions);
- a per-step head squeezes all N series through one d_model-wide state (32 dims for 370 series),
  so a flow-matching MLP over N dimensions underfits.

Here every *series* is a token (as in iTransformer), so attention mixes information across
series, and every token carries its own H-step future path. Per-series token features:
- its scaled last ``context`` values and seasonal-lag values for each future step
  (z[t - l] for l in ``lags``, which must all be >= H so they are observed),
- log1p(scale), a learned series embedding, and the future time features (shared);
- optionally (``extra_quantiles`` = Q > 0) Q external quantile forecasts for each future step,
  e.g. Chronos-2's marginals (E4: the foundation model supplies the marginals, this model learns
  the joint distribution). They are scaled and transformed like the history.

Objectives (``head``):
- ``flow_matching``: the token transformer is the velocity field v(x_t, t | history) over the
  whole H x N path (rectified flow; cf. TSFlow, PathFM). Sampling: ``steps`` midpoint steps.
- ``energy``: the token transformer is a generator; each token gets its own noise vector and
  attention turns independent noise into cross-series dependence. Trained with the energy score
  over the flattened H x N path; sampling is one pass.
"""

from __future__ import annotations

import torch
from torch import nn

from .data import Batch
from .heads.energy import energy_score_loss
from .heads.flow_matching import _time_embed
from .model import mean_scale


class HorizonForecaster(nn.Module):
    def __init__(self, num_series: int, num_time_features: int, horizon: int = 24,
                 head: str = "flow_matching", d_model: int = 64, num_layers: int = 3,
                 num_heads: int = 4, context: int = 24, lags: tuple[int, ...] = (24, 168),
                 dropout: float = 0.1, transform: str = "none", steps: int = 32, m: int = 4,
                 fm_repeats: int = 2, noise_dim: int = 32, extra_quantiles: int = 0):
        super().__init__()
        if head not in ("flow_matching", "energy"):
            raise ValueError(f"unknown head {head!r} for the horizon model")
        if transform not in ("none", "asinh"):
            raise ValueError(f"unknown transform {transform!r}")
        lags = tuple(sorted(lag for lag in lags if lag >= horizon))
        if not lags:
            raise ValueError("need at least one seasonal lag >= horizon")
        self.num_series, self.horizon, self.context, self.lags = num_series, horizon, context, lags
        self.head, self.transform, self.steps, self.m = head, transform, steps, m
        self.fm_repeats, self.noise_dim = fm_repeats, noise_dim
        self.past_len = max(context, max(lags))
        self.extra_quantiles = extra_quantiles
        feat = context + len(lags) * horizon + 1 + extra_quantiles * horizon
        self.feat_proj = nn.Sequential(nn.Linear(feat, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.series_emb = nn.Parameter(0.02 * torch.randn(num_series, d_model))
        self.tf_proj = nn.Linear(horizon * num_time_features, d_model)
        in_dim = horizon + 32 if head == "flow_matching" else noise_dim
        self.x_proj = nn.Linear(in_dim, d_model)
        layer = nn.TransformerEncoderLayer(d_model, num_heads, 4 * d_model, dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.mixer = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, horizon))

    # ---- shared pieces -------------------------------------------------------------------
    def _fwd(self, y):
        return torch.asinh(y) if self.transform == "asinh" else y

    def _inv(self, y):
        return torch.sinh(y) if self.transform == "asinh" else y

    def scale_of(self, past: torch.Tensor) -> torch.Tensor:
        return mean_scale(past[:, -self.context :])

    def _cond(self, batch: Batch, scale: torch.Tensor) -> torch.Tensor:
        """Per-series conditioning tokens [B, N, d]."""
        past, P, H = batch.past, batch.past.shape[1], self.horizon
        y = self._fwd(past / scale)  # [B, P, N]
        parts = [y[:, P - self.context :]]
        parts += [y[:, P - lag : P - lag + H] for lag in self.lags]
        parts.append(torch.log1p(scale))
        if self.extra_quantiles:
            if batch.extra is None or batch.extra.shape[1] != self.extra_quantiles:
                raise ValueError(f"model expects {self.extra_quantiles} extra quantiles per step")
            q = self._fwd(batch.extra / scale[:, None])  # [B, Q, H, N]
            parts.append(q.flatten(1, 2))  # [B, Q * H, N]
        feats = torch.cat(parts, dim=1).transpose(1, 2)  # [B, N, feat]
        tf = batch.time_feat[:, P : P + H].flatten(1)  # [B, H * F]
        return self.feat_proj(feats) + self.series_emb + self.tf_proj(tf)[:, None]

    def _mix(self, cond: torch.Tensor, x_in: torch.Tensor) -> torch.Tensor:
        """cond [B', N, d], x_in [B', N, in_dim] -> per-series H-vectors [B', N, H]."""
        return self.out(self.mixer(cond + self.x_proj(x_in)))

    def _velocity(self, cond, xt, t):  # xt [B', N, H], t [B']
        temb = _time_embed(t)[:, None].expand(-1, xt.shape[1], -1)
        return self._mix(cond, torch.cat([xt, temb], dim=-1))

    def _generate(self, cond):
        eps = torch.randn(*cond.shape[:2], self.noise_dim, device=cond.device)
        return self._mix(cond, eps)

    # ---- training / sampling ---------------------------------------------------------------
    def loss(self, batch: Batch) -> torch.Tensor:
        scale = self.scale_of(batch.past)
        cond = self._cond(batch, scale)
        x1 = self._fwd(batch.future / scale).transpose(1, 2)  # [B, N, H]
        if self.head == "flow_matching":
            r = self.fm_repeats  # several noise levels per target: cheap extra signal
            cond, x1 = cond.repeat_interleave(r, 0), x1.repeat_interleave(r, 0)
            x0 = torch.randn_like(x1)
            t = torch.rand(x1.shape[0], device=x1.device)
            xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
            return (self._velocity(cond, xt, t) - (x1 - x0)).square().mean()
        B = cond.shape[0]
        draws = self._generate(cond.repeat_interleave(self.m, 0))  # [B*m, N, H]
        draws = draws.reshape(B, self.m, -1)
        return energy_score_loss(draws, x1.reshape(B, -1))

    @torch.no_grad()
    def sample(self, batch: Batch, num_samples: int = 100) -> torch.Tensor:
        """Sample paths [B, S, H, N] in the original scale."""
        B, _, N = batch.past.shape
        scale = self.scale_of(batch.past)
        cond = self._cond(batch, scale).repeat_interleave(num_samples, 0)
        if self.head == "flow_matching":
            x = torch.randn(cond.shape[0], N, self.horizon, device=cond.device)
            dt = 1.0 / self.steps
            for i in range(self.steps):
                t = torch.full((x.shape[0],), i * dt, device=x.device)
                v = self._velocity(cond, x, t)
                v = self._velocity(cond, x + 0.5 * dt * v, t + 0.5 * dt)
                x = x + dt * v
        else:
            x = self._generate(cond)
        y = self._inv(x.transpose(1, 2)) * scale.repeat_interleave(num_samples, 0)  # [B*S, H, N]
        return y.reshape(B, num_samples, self.horizon, N)
