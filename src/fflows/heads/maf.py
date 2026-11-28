"""Conditional Masked Autoregressive Flow (Papamakarios et al. 2017), as used in TMAF / V1."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class MaskedLinear(nn.Linear):
    def __init__(self, in_f: int, out_f: int, mask: torch.Tensor):
        super().__init__(in_f, out_f)
        self.register_buffer("mask", mask.float())

    def forward(self, x):
        return F.linear(x, self.weight * self.mask, self.bias)


class MADE(nn.Module):
    """Outputs (mu, log_scale) with output i depending only on x_{<i} (and on cond)."""

    def __init__(self, dim: int, hidden: int, cond_dim: int, num_hidden: int = 2):
        super().__init__()
        self.dim = dim
        d_in = torch.arange(1, dim + 1)
        d_h = (torch.arange(hidden) % max(dim - 1, 1)) + 1
        layers, prev = [], d_in
        for i in range(num_hidden):
            layers.append(MaskedLinear(len(prev), hidden, d_h[:, None] >= prev[None, :]))
            prev = d_h
        self.hidden = nn.ModuleList(layers)
        out_mask = d_in[:, None] > d_h[None, :]
        self.out = MaskedLinear(hidden, 2 * dim, out_mask.repeat(2, 1))
        self.cond = nn.Linear(cond_dim, hidden)

    def forward(self, x, cond):
        h = F.gelu(self.hidden[0](x) + self.cond(cond))
        for layer in self.hidden[1:]:
            h = F.gelu(layer(h))
        mu, log_s = self.out(h).chunk(2, dim=-1)
        return mu, 3.0 * torch.tanh(log_s / 3.0)  # soft clamp: V1 saw NaN/inf blow-ups


class MAFHead(nn.Module):
    def __init__(self, dim: int, cond_dim: int, num_flows: int = 3, hidden: int | None = None,
                 num_hidden: int = 2):
        super().__init__()
        hidden = hidden or max(128, 2 * dim)
        self.dim = dim
        self.mades = nn.ModuleList(MADE(dim, hidden, cond_dim, num_hidden) for _ in range(num_flows))

    def log_prob(self, x, cond):
        u, logdet = x, torch.zeros(x.shape[:-1], device=x.device)
        for made in self.mades:  # data -> noise: parallel over dimensions
            mu, log_s = made(u, cond)
            u = ((u - mu) * torch.exp(-log_s)).flip(-1)
            logdet = logdet - log_s.sum(-1)
        base = -0.5 * (u**2).sum(-1) - 0.5 * self.dim * math.log(2 * math.pi)
        return base + logdet

    def loss(self, x, cond):
        return -self.log_prob(x, cond).mean() / self.dim  # NLL per dimension

    @torch.no_grad()
    def sample(self, cond):
        u = torch.randn(*cond.shape[:-1], self.dim, device=cond.device)
        for made in reversed(self.mades):  # noise -> data: sequential over dimensions
            u = u.flip(-1)
            x = torch.zeros_like(u)
            for i in range(self.dim):
                mu, log_s = made(x, cond)
                x[..., i] = u[..., i] * torch.exp(log_s[..., i]) + mu[..., i]
            u = x
        return u
