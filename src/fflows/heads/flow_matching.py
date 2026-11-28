"""Conditional flow-matching head (rectified / linear path), the 2025-26 successor to MAF heads.

Training is simulation-free: x_t = (1 - t) x0 + t x1, regress v(x_t, t, h) onto x1 - x0.
Sampling integrates the ODE with `steps` Euler (or midpoint) steps, so cost is O(steps), not
O(N) sequential passes like MAF sampling.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def _time_embed(t: torch.Tensor, dim: int = 32) -> torch.Tensor:
    freqs = torch.exp(torch.arange(dim // 2, device=t.device) * (-math.log(1e3) / (dim // 2)))
    a = t[..., None] * freqs * 2 * math.pi
    return torch.cat([a.sin(), a.cos()], dim=-1)


class FlowMatchingHead(nn.Module):
    def __init__(self, dim: int, cond_dim: int, hidden: int = 512, depth: int = 3, steps: int = 32,
                 solver: str = "midpoint"):
        super().__init__()
        self.dim, self.steps, self.solver = dim, steps, solver
        layers, d = [], dim + 32 + cond_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers.append(nn.Linear(d, dim))
        self.net = nn.Sequential(*layers)

    def velocity(self, x, t, cond):
        return self.net(torch.cat([x, _time_embed(t), cond], dim=-1))

    def loss(self, x1, cond):
        x0 = torch.randn_like(x1)
        t = torch.rand(x1.shape[:-1], device=x1.device)
        xt = (1 - t[..., None]) * x0 + t[..., None] * x1
        return ((self.velocity(xt, t, cond) - (x1 - x0)) ** 2).mean()

    @torch.no_grad()
    def sample(self, cond):
        x = torch.randn(*cond.shape[:-1], self.dim, device=cond.device)
        dt = 1.0 / self.steps
        for i in range(self.steps):
            t = torch.full(x.shape[:-1], i * dt, device=x.device)
            v = self.velocity(x, t, cond)
            if self.solver == "midpoint":
                v = self.velocity(x + 0.5 * dt * v, t + 0.5 * dt, cond)
            x = x + dt * v
        return x
