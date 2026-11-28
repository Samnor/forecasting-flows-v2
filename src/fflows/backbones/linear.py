"""Subquadratic backbones that need optional (mostly CUDA-only) packages.

- Gated DeltaNet / DeltaNet / GLA via `flash-linear-attention` (fla), Triton kernels, CUDA.
- Mamba-2 via `mamba-ssm`, CUDA.
- Reformer via `reformer-pytorch` (the implementation V1 used), runs anywhere.

The fla and mamba wrappers are written against those packages' documented layer APIs but have
NOT been run yet (no CUDA on the dev machine). First task on a GPU box: run
scripts/memory_sweep.py with these backbones and fix any API drift.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def _mlp(d: int) -> nn.Module:
    return nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))


class _ResidualStack(nn.Module):
    """Pre-norm [mixer -> MLP] blocks around an arbitrary causal token mixer."""

    def __init__(self, d_model: int, mixers: list[nn.Module]):
        super().__init__()
        self.mixers = nn.ModuleList(mixers)
        self.n1 = nn.ModuleList(nn.RMSNorm(d_model) for _ in mixers)
        self.n2 = nn.ModuleList(nn.RMSNorm(d_model) for _ in mixers)
        self.mlps = nn.ModuleList(_mlp(d_model) for _ in mixers)
        self.norm = nn.RMSNorm(d_model)

    def forward(self, x):
        for mix, n1, n2, mlp in zip(self.mixers, self.n1, self.n2, self.mlps):
            o = mix(n1(x))
            if isinstance(o, tuple):  # fla layers return (output, attentions, past_key_values)
                o = o[0]
            x = x + o
            x = x + mlp(n2(x))
        return self.norm(x)


class FLABackbone(_ResidualStack):
    def __init__(self, d_model: int, num_layers: int, layer: str, num_heads: int = 4, **kw):
        try:
            import fla.layers as fl
        except ImportError as e:
            raise ImportError(
                "pip install 'fflows[cuda]' (flash-linear-attention needs Linux + NVIDIA GPU)"
            ) from e
        cls = getattr(fl, layer)
        super().__init__(d_model, [cls(hidden_size=d_model, num_heads=num_heads, **kw)
                                   for _ in range(num_layers)])


class Mamba2Backbone(_ResidualStack):
    def __init__(self, d_model: int, num_layers: int, d_state: int = 64, headdim: int = 32, **kw):
        try:
            from mamba_ssm import Mamba2
        except ImportError as e:
            raise ImportError("pip install 'fflows[cuda]' (mamba-ssm needs Linux + NVIDIA GPU)") from e
        super().__init__(d_model, [Mamba2(d_model=d_model, d_state=d_state, headdim=headdim, **kw)
                                   for _ in range(num_layers)])


class ReformerBackbone(nn.Module):
    """Causal LSH Reformer (lucidrains/reformer-pytorch), for continuity with V1."""

    def __init__(self, d_model: int, num_layers: int, num_heads: int = 4, bucket_size: int = 32,
                 n_hashes: int = 4, **kw):
        super().__init__()
        try:
            from reformer_pytorch import Reformer
        except ImportError as e:
            raise ImportError("pip install 'fflows[reformer]'") from e
        self.net = Reformer(dim=d_model, depth=num_layers, heads=num_heads, causal=True,
                            bucket_size=bucket_size, n_hashes=n_hashes, **kw)
        self.multiple = 2 * bucket_size
        self.norm = nn.LayerNorm(d_model)  # final norm, as in the Transformer backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        L = x.shape[1]
        pad = (-L) % self.multiple  # LSH needs L divisible by 2*bucket; right-pad is safe (causal)
        return self.norm(self.net(F.pad(x, (0, 0, 0, pad)))[:, :L])
