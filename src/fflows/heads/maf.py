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
        for _ in range(num_hidden):
            layers.append(MaskedLinear(len(prev), hidden, d_h[:, None] >= prev[None, :]))
            prev = d_h
        self.hidden = nn.ModuleList(layers)
        out_mask = d_in[:, None] > d_h[None, :]
        self.out = MaskedLinear(hidden, 2 * dim, out_mask.repeat(2, 1))
        self.cond = nn.Linear(cond_dim, hidden)

    def forward(self, x, cond):
        h = F.elu(self.hidden[0](x) + self.cond(cond))
        for layer in self.hidden[1:]:
            h = F.elu(layer(h))
        mu, log_s = self.out(h).chunk(2, dim=-1)
        return mu, 3.0 * torch.tanh(log_s / 3.0)  # soft clamp: V1 saw NaN/inf blow-ups


class BatchNormFlow(nn.Module):
    """Batch normalisation as a bijection (Dinh et al. 2017; used between MADEs in pytorch-ts).
    Batch statistics in training, running statistics at eval/sampling time."""

    def __init__(self, dim: int, momentum: float = 0.9, eps: float = 1e-5):
        super().__init__()
        self.momentum, self.eps = momentum, eps
        self.log_gamma = nn.Parameter(torch.zeros(dim))
        self.beta = nn.Parameter(torch.zeros(dim))
        self.register_buffer("running_mean", torch.zeros(dim))
        self.register_buffer("running_var", torch.ones(dim))

    def forward(self, x):  # data -> noise direction
        if self.training:
            flat = x.reshape(-1, x.shape[-1])
            mean, var = flat.mean(0), flat.var(0, unbiased=False)
            with torch.no_grad():
                self.running_mean.mul_(self.momentum).add_((1 - self.momentum) * mean)
                self.running_var.mul_(self.momentum).add_((1 - self.momentum) * var)
        else:
            mean, var = self.running_mean, self.running_var
        y = self.log_gamma.exp() * (x - mean) / torch.sqrt(var + self.eps) + self.beta
        logdet = (self.log_gamma - 0.5 * torch.log(var + self.eps)).sum()
        return y, logdet

    def inverse(self, y):
        x_hat = (y - self.beta) * torch.exp(-self.log_gamma)
        return x_hat * torch.sqrt(self.running_var + self.eps) + self.running_mean


class MAFHead(nn.Module):
    """K x [MADE -> (BatchNorm) -> reverse order]. Defaults follow Rasul et al. 2020 App. D.2
    (hidden 100, 2 hidden layers, ELU) with pytorch-ts' default of 3 blocks."""

    def __init__(self, dim: int, cond_dim: int, num_flows: int = 3, hidden: int = 100,
                 num_hidden: int = 2, batch_norm: bool = True):
        super().__init__()
        self.dim = dim
        self.mades = nn.ModuleList(MADE(dim, hidden, cond_dim, num_hidden) for _ in range(num_flows))
        self.bns = nn.ModuleList(BatchNormFlow(dim) if batch_norm else nn.Identity()
                                 for _ in range(num_flows))

    def log_prob(self, x, cond):
        u, logdet = x, torch.zeros(x.shape[:-1], device=x.device)
        for made, bn in zip(self.mades, self.bns):  # data -> noise: parallel over dimensions
            mu, log_s = made(u, cond)
            u = (u - mu) * torch.exp(-log_s)
            logdet = logdet - log_s.sum(-1)
            if isinstance(bn, BatchNormFlow):
                u, ld = bn(u)
                logdet = logdet + ld
            u = u.flip(-1)
        base = -0.5 * (u**2).sum(-1) - 0.5 * self.dim * math.log(2 * math.pi)
        return base + logdet

    def loss(self, x, cond):
        return -self.log_prob(x, cond).mean() / self.dim  # NLL per dimension

    @torch.no_grad()
    def sample(self, cond):
        u = torch.randn(*cond.shape[:-1], self.dim, device=cond.device)
        for made, bn in zip(reversed(self.mades), reversed(self.bns)):  # sequential over dims
            u = u.flip(-1)
            if isinstance(bn, BatchNormFlow):
                u = bn.inverse(u)
            x = torch.zeros_like(u)
            for i in range(self.dim):
                mu, log_s = made(x, cond)
                x[..., i] = u[..., i] * torch.exp(log_s[..., i]) + mu[..., i]
            u = x
        return u
