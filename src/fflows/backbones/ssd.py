"""Pure-PyTorch chunked gated linear attention with a scalar data-dependent decay per head:
the state-space-duality (SSD) form of Mamba-2 / GLA-with-scalar-gates.

    S_t = a_t S_{t-1} + k_t v_t^T,     o_t = q_t^T S_t,     a_t = exp(log_a_t) in (0, 1]

Computed chunkwise: quadratic attention inside chunks of size ``chunk`` with decay weights
exp(b_i - b_j), plus a recurrent (dk x dv) state carried between chunks. Memory and time are
O(L * chunk) instead of O(L^2), and the model has an O(1)-state recurrent form for inference.

This runs anywhere (CPU / MPS / CUDA) but is not a fused kernel; on CUDA compare against the
`fla` / `mamba-ssm` kernels (gated_deltanet, gla, mamba2 backbones) for speed.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def ssd_chunked(q, k, v, log_a, chunk: int = 64):
    """q, k: [B, h, L, dk]; v: [B, h, L, dv]; log_a: [B, h, L] (<= 0). Returns [B, h, L, dv]."""
    B, h, L, dk = q.shape
    dv = v.shape[-1]
    pad = (-L) % chunk
    if pad:  # right-pad: causal, padded steps never influence earlier outputs
        q, k, v = (F.pad(t, (0, 0, 0, pad)) for t in (q, k, v))
        log_a = F.pad(log_a, (0, pad))
    n = q.shape[2] // chunk
    q, k, v = (t.reshape(B, h, n, chunk, -1) for t in (q, k, v))
    b = log_a.reshape(B, h, n, chunk).cumsum(-1)  # within-chunk cumulative log decay
    causal = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).tril()
    diff = b[..., :, None] - b[..., None, :]
    decay = torch.where(causal, diff, torch.full_like(diff, -float("inf"))).exp()
    o = (q @ k.transpose(-1, -2) * decay) @ v  # intra-chunk
    state = q.new_zeros(B, h, dk, dv)
    inter = []
    for c in range(n):  # inter-chunk recurrence over n = L / chunk steps
        bc = b[:, :, c]  # [B, h, chunk]
        inter.append((q[:, :, c] * bc.exp()[..., None]) @ state)
        w = (bc[..., -1:] - bc).exp()[..., None]  # decay from each step to chunk end
        state = bc[..., -1].exp()[..., None, None] * state + (k[:, :, c] * w).transpose(-1, -2) @ v[:, :, c]
    o = o + torch.stack(inter, dim=2)
    return o.reshape(B, h, n * chunk, dv)[:, :, :L]


def ssd_recurrent(q, k, v, log_a):
    """Reference step-by-step recurrence (slow; used in tests)."""
    B, h, L, dk = q.shape
    state = q.new_zeros(B, h, dk, v.shape[-1])
    out = []
    for t in range(L):
        state = log_a[:, :, t].exp()[..., None, None] * state + k[:, :, t, :, None] * v[:, :, t, None, :]
        out.append((q[:, :, t, None, :] @ state)[:, :, 0])
    return torch.stack(out, dim=2)


class SSDMixer(nn.Module):
    def __init__(self, d_model: int, num_heads: int = 4, chunk: int = 64, expand: int = 2):
        super().__init__()
        self.h, self.chunk = num_heads, chunk
        d_inner = expand * d_model
        assert d_inner % num_heads == 0
        self.dk = d_inner // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_inner, bias=False)
        self.gate = nn.Linear(d_model, d_inner, bias=False)
        self.log_a = nn.Linear(d_model, num_heads)
        # init decays spread over time-scales ~ 1..256 steps (as Mamba initialises dt)
        with torch.no_grad():
            self.log_a.bias.copy_(torch.log(torch.expm1(torch.logspace(0, 2.4, num_heads))))
        self.norm = nn.RMSNorm(self.dk)
        self.out = nn.Linear(d_inner, d_model, bias=False)

    def forward(self, x):
        B, L, _ = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        q = F.normalize(F.silu(q), dim=-1)
        k = F.normalize(F.silu(k), dim=-1)
        log_a = -1.0 / F.softplus(self.log_a(x)).transpose(1, 2).clamp_min(1e-4)  # [B, h, L]
        o = ssd_chunked(q, k, v, log_a.clamp_min(-20.0), self.chunk)  # [B, h, L, dk]
        o = self.norm(o).transpose(1, 2).reshape(B, L, -1)
        return self.out(o * F.silu(self.gate(x)))


class SSDBackbone(nn.Module):
    def __init__(self, d_model: int, num_layers: int, num_heads: int = 4, chunk: int = 64,
                 expand: int = 2):
        super().__init__()
        from .linear import _ResidualStack

        self.stack = _ResidualStack(d_model, [SSDMixer(d_model, num_heads, chunk, expand)
                                              for _ in range(num_layers)])

    def forward(self, x):
        return self.stack(x)
