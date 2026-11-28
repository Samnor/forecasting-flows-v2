"""Independent Gaussian head: a sanity baseline with no cross-series dependence.

Useful as a control for metric discrimination: CRPS-sum should punish it, the energy and
variogram scores should punish it more clearly.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class DiagGaussianHead(nn.Module):
    def __init__(self, dim: int, cond_dim: int):
        super().__init__()
        self.dim = dim
        self.proj = nn.Linear(cond_dim, 2 * dim)

    def _params(self, cond):
        mu, s = self.proj(cond).chunk(2, dim=-1)
        return mu, F.softplus(s) + 1e-4

    def loss(self, x, cond):
        mu, sigma = self._params(cond)
        nll = 0.5 * ((x - mu) / sigma) ** 2 + sigma.log() + 0.5 * math.log(2 * math.pi)
        return nll.mean()

    @torch.no_grad()
    def sample(self, cond):
        mu, sigma = self._params(cond)
        return mu + sigma * torch.randn_like(mu)
