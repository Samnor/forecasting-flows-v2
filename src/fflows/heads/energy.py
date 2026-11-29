"""Energy-score head: a conditional generator x = g(h, eps) trained by minimising the energy
score, a strictly proper scoring rule for multivariate distributions (Gneiting & Raftery 2007;
used as a training loss by Engression, Shen & Meinshausen 2025, and EnTransformer, 2026).

    ES(P, y) = E||X - y|| - 1/2 E||X - X'||,   X, X' ~ P independent

Unlike a normalizing flow there is no density to maximise, so a point mass (Solar's night-time
zeros) cannot make the loss diverge; unlike flow matching, sampling is one forward pass.
The loss uses ``m`` draws per target: the first term averages all m, the second the m
cyclically shifted pairs (X_j, X_{j+1}), which is unbiased because the draws are independent.
"""

from __future__ import annotations

import torch
from torch import nn


def _norm(d: torch.Tensor) -> torch.Tensor:
    return (d.square().sum(-1) + 1e-8).sqrt()  # eps keeps the gradient finite at 0


def energy_score_loss(draws: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """draws [..., m, D], target [..., D] -> mean energy-score estimate (scalar)."""
    t1 = _norm(draws - target.unsqueeze(-2)).mean(-1)
    t2 = _norm(draws - draws.roll(1, dims=-2)).mean(-1)
    return (t1 - 0.5 * t2).mean()


class EnergyScoreHead(nn.Module):
    def __init__(self, dim: int, cond_dim: int, hidden: int = 512, depth: int = 3,
                 noise_dim: int | None = None, m: int = 8):
        super().__init__()
        self.dim, self.m = dim, m
        self.noise_dim = noise_dim or dim
        layers, d = [], cond_dim + self.noise_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers.append(nn.Linear(d, dim))
        self.net = nn.Sequential(*layers)

    def generate(self, cond: torch.Tensor) -> torch.Tensor:
        eps = torch.randn(*cond.shape[:-1], self.noise_dim, device=cond.device, dtype=cond.dtype)
        return self.net(torch.cat([cond, eps], dim=-1))

    def loss(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        cond_m = cond.unsqueeze(-2).expand(*cond.shape[:-1], self.m, cond.shape[-1])
        return energy_score_loss(self.generate(cond_m), x)

    @torch.no_grad()
    def sample(self, cond: torch.Tensor) -> torch.Tensor:
        return self.generate(cond)
