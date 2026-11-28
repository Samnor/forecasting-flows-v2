"""Backbone-conditioned flow forecaster (the V2 generalisation of TMAF / RMAF).

At step t the backbone reads [z_{t-1} / scale, log1p(scale), time features of t] and its output
h_t conditions the emission head p(z_t / scale | h_t). Training is teacher-forced over the whole
context + horizon window; forecasting is autoregressive over the horizon with sample paths.
"""

from __future__ import annotations

import torch
from torch import nn

from .backbones import build_backbone
from .data import Batch
from .heads import build_head


class FlowForecaster(nn.Module):
    def __init__(self, num_series: int, num_time_features: int, backbone: str = "transformer",
                 head: str = "maf", d_model: int = 128, num_layers: int = 3, num_heads: int = 4,
                 backbone_kw: dict | None = None, head_kw: dict | None = None):
        super().__init__()
        self.num_series = num_series
        self.in_proj = nn.Linear(2 * num_series + num_time_features, d_model)
        self.backbone = build_backbone(backbone, d_model, num_layers, num_heads, **(backbone_kw or {}))
        self.head = build_head(head, num_series, d_model, **(head_kw or {}))

    @staticmethod
    def scale_of(past: torch.Tensor) -> torch.Tensor:
        return past.abs().mean(dim=1, keepdim=True).clamp_min(1e-3)  # [B, 1, N] mean scaling

    def _inputs(self, z_prev, scale, time_feat):
        s = torch.log1p(scale).expand_as(z_prev)
        return self.in_proj(torch.cat([z_prev / scale, s, time_feat], dim=-1))

    def loss(self, batch: Batch) -> torch.Tensor:
        z = torch.cat([batch.past, batch.future], dim=1)  # [B, L, N]
        scale = self.scale_of(batch.past)
        x = self._inputs(z[:, :-1], scale, batch.time_feat[:, 1:])
        h = self.backbone(x)  # h[:, t] predicts z[:, t + 1]
        return self.head.loss(z[:, 1:] / scale, h)

    @torch.no_grad()
    def sample(self, batch: Batch, num_samples: int = 100) -> torch.Tensor:
        """Returns sample paths [B, S, H, N] in the original scale."""
        B, C, N = batch.past.shape
        H = batch.time_feat.shape[1] - C
        rep = lambda t: t.repeat_interleave(num_samples, dim=0)
        z = rep(batch.past)
        tf = rep(batch.time_feat)
        scale = self.scale_of(z)
        for _ in range(H):  # TODO: recurrent-state / KV caching for long horizons
            L = z.shape[1]
            h_last = self.backbone(self._inputs(z, scale, tf[:, 1 : L + 1]))[:, -1]  # predicts z[L]
            z_next = self.head.sample(h_last) * scale[:, 0]
            z = torch.cat([z, z_next[:, None]], dim=1)
        return z[:, C:].reshape(B, num_samples, H, N)
