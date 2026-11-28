"""LSTM backbone: the LSTM-MAF / LSTM-RealNVP baselines of Rasul et al. (2020)."""

from __future__ import annotations

from torch import nn


class LSTMBackbone(nn.Module):
    def __init__(self, d_model: int, num_layers: int, dropout: float = 0.1):
        super().__init__()
        self.rnn = nn.LSTM(d_model, d_model, num_layers, batch_first=True,
                           dropout=dropout if num_layers > 1 else 0.0)

    def forward(self, x):
        return self.rnn(x)[0]
