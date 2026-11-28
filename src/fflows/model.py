"""Backbone-conditioned flow forecaster (the V2 generalisation of TMAF / RMAF).

Following Rasul et al. (2020) / pytorch-ts TempFlow: inputs at step t are the lagged values
z_{t-l} / scale for l in ``lags`` (default [1, 24, 168] for hourly data), log1p(scale) and time
features; the backbone output h_t conditions the emission head p(z_t / scale | h_t).

The backbone runs over ``context + horizon`` positions (teacher-forced in training); the batch
"past" holds ``context + max(lags)`` steps so the lags of the first position are observed.
Forecasting is autoregressive over the horizon with sample paths.
"""

from __future__ import annotations

import torch
from torch import nn

from .backbones import build_backbone
from .data import Batch
from .heads import build_head


def mean_scale(past: torch.Tensor, min_scale: float = 1e-10) -> torch.Tensor:
    """GluonTS MeanScaler: mean |z| over the context; all-zero series fall back to the batch's
    mean positive scale (Solar is all zeros at night). past [B, C, N] -> [B, 1, N]."""
    s = past.abs().mean(dim=1, keepdim=True)
    pos = s > min_scale
    default = s[pos].mean() if pos.any() else torch.ones((), device=s.device)
    return torch.where(pos, s, default)


class FlowForecaster(nn.Module):
    def __init__(self, num_series: int, num_time_features: int, backbone: str = "transformer",
                 head: str = "maf", d_model: int = 32, num_layers: int = 3, num_heads: int = 8,
                 context: int = 24, lags: tuple[int, ...] = (1, 24, 168),
                 backbone_kw: dict | None = None, head_kw: dict | None = None,
                 jitter: float = 0.0, transform: str = "none"):
        super().__init__()
        self.num_series, self.context, self.lags = num_series, context, tuple(lags)
        # Dequantisation: Gaussian noise (std in scaled units) added to training targets only.
        # Point masses (Solar's night-time zeros) otherwise let a flow collapse onto them.
        self.jitter = jitter
        # Optional variance-stabilising transform of scaled values (inputs and targets):
        # "asinh" compresses rare extreme ratios (Electricity has series at ~900x their context
        # scale) that otherwise dominate a squared-error objective such as flow matching.
        if transform not in ("none", "asinh"):
            raise ValueError(f"unknown transform {transform!r}")
        self.transform = transform
        self.past_len = context + max(self.lags)
        self.in_proj = nn.Linear(num_series * (len(self.lags) + 1) + num_time_features, d_model)
        self.backbone = build_backbone(backbone, d_model, num_layers, num_heads, **(backbone_kw or {}))
        self.head = build_head(head, num_series, d_model, **(head_kw or {}))

    def _inputs(self, z: torch.Tensor, scale: torch.Tensor, tf: torch.Tensor, stop: int):
        """Embeddings for positions [past_len - context, stop) given values z[:, :stop - 1]."""
        pos = torch.arange(self.past_len - self.context, stop, device=z.device)
        lagged = torch.cat([z[:, pos - lag] for lag in self.lags], dim=-1)  # [B, L, N * n_lags]
        s = scale.repeat(1, 1, len(self.lags))
        feats = [self._fwd(lagged / s), torch.log1p(scale).expand(-1, len(pos), -1), tf[:, pos]]
        return self.in_proj(torch.cat(feats, dim=-1)), pos

    def _fwd(self, y):
        return torch.asinh(y) if self.transform == "asinh" else y

    def _inv(self, y):
        return torch.sinh(y) if self.transform == "asinh" else y

    def scale_of(self, past: torch.Tensor) -> torch.Tensor:
        return mean_scale(past[:, -self.context :])

    def loss(self, batch: Batch) -> torch.Tensor:
        z = torch.cat([batch.past, batch.future], dim=1)  # [B, P + H, N]
        scale = self.scale_of(batch.past)
        x, pos = self._inputs(z, scale, batch.time_feat, z.shape[1])
        target = self._fwd(z[:, pos] / scale)
        if self.jitter > 0 and self.training:
            target = target + self.jitter * torch.randn_like(target)
        return self.head.loss(target, self.backbone(x))

    @torch.no_grad()
    def sample(self, batch: Batch, num_samples: int = 100) -> torch.Tensor:
        """Returns sample paths [B, S, H, N] in the original scale."""
        B, P, N = batch.past.shape
        H = batch.time_feat.shape[1] - P
        past = batch.past.repeat_interleave(num_samples, dim=0)
        tf = batch.time_feat.repeat_interleave(num_samples, dim=0)
        scale = self.scale_of(past)
        # Always run the backbone over the full, fixed-length window (as in training). Not-yet
        # sampled steps hold the latest value. For exactly causal backbones this changes nothing;
        # for content-based ones (LSH bucketing in the Reformer) it keeps the token population
        # the same as in training instead of padding (which put all pads in one LSH bucket).
        z = torch.cat([past, past[:, -1:].expand(-1, H, -1)], dim=1)
        for k in range(H):  # TODO: recurrent-state / KV caching for long horizons
            h = self.backbone(self._inputs(z, scale, tf, P + H)[0])[:, self.context + k]
            z_next = self._inv(self.head.sample(h)) * scale[:, 0]  # predicts z[P + k]
            z = torch.cat([z[:, : P + k], z_next[:, None].expand(-1, H - k, -1)], dim=1)
        return z[:, P:].reshape(B, num_samples, H, N)
