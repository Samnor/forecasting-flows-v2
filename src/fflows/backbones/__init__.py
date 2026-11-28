"""Causal sequence backbones: [B, L, d_model] -> [B, L, d_model], output t sees inputs <= t.

All backbones are causal (decoder-only) so that every 2026-era subquadratic mixer (SSMs, gated
linear attention) is a drop-in swap. V1 used an encoder-decoder Transformer/Reformer; see
docs/research-plan.md for why V2 standardises on decoder-only.
"""

from __future__ import annotations

from torch import nn

from .rnn import LSTMBackbone
from .transformer import TransformerBackbone

# name -> (constructor, short description). CUDA-only entries import lazily.
_FLA_LAYERS = {
    "gated_deltanet": "GatedDeltaNet",
    "deltanet": "DeltaNet",
    "gla": "GatedLinearAttention",
}


def build_backbone(name: str, d_model: int, num_layers: int, num_heads: int = 4, **kw) -> nn.Module:
    if name == "transformer":
        return TransformerBackbone(d_model, num_layers, num_heads, **kw)
    if name == "lstm":
        return LSTMBackbone(d_model, num_layers, **kw)
    if name in _FLA_LAYERS:
        from .linear import FLABackbone

        return FLABackbone(d_model, num_layers, _FLA_LAYERS[name], num_heads=num_heads, **kw)
    if name == "ssd":  # pure-PyTorch Mamba-2-style SSD; runs on CPU / MPS
        from .ssd import SSDBackbone

        return SSDBackbone(d_model, num_layers, num_heads, **kw)
    if name == "mamba2":
        from .linear import Mamba2Backbone

        return Mamba2Backbone(d_model, num_layers, **kw)
    if name == "reformer":
        from .linear import ReformerBackbone

        return ReformerBackbone(d_model, num_layers, num_heads, **kw)
    if name == "xlstm":
        raise NotImplementedError(
            "xLSTM backbone not wired up yet: see docs/research-plan.md (E1) and the `xlstm` package."
        )
    raise ValueError(f"unknown backbone {name!r}")


BACKBONES = ["transformer", "lstm", "ssd", *_FLA_LAYERS, "mamba2", "reformer", "xlstm"]
