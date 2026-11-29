"""Emission heads p(z_t | h_t) over the N-dimensional vector of all series at one time step.

Interface: ``loss(x [..., N], cond [..., C]) -> scalar`` and ``sample(cond [..., C]) -> [..., N]``.
"""

from __future__ import annotations

from torch import nn

from .energy import EnergyScoreHead
from .flow_matching import FlowMatchingHead
from .gaussian import DiagGaussianHead
from .maf import MAFHead


def build_head(name: str, dim: int, cond_dim: int, **kw) -> nn.Module:
    if name == "maf":
        return MAFHead(dim, cond_dim, **kw)
    if name == "flow_matching":
        return FlowMatchingHead(dim, cond_dim, **kw)
    if name == "energy":
        return EnergyScoreHead(dim, cond_dim, **kw)
    if name == "gaussian":
        return DiagGaussianHead(dim, cond_dim)
    raise ValueError(f"unknown head {name!r}")


HEADS = ["maf", "flow_matching", "energy", "gaussian"]
