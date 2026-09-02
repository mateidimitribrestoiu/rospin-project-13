"""Bidirectional LSTM crop classifier for variable-length parcel sequences."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class LSTMClassifier(nn.Module):
    def __init__(
        self,
        num_bands: int,
        num_classes: int,
        hidden_size: int = 128,
        num_layers: int = 3,
        dropout: float = 0.2,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.bidirectional = bidirectional
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.input_norm = nn.LayerNorm(num_bands)
        self.lstm = nn.LSTM(
            input_size=num_bands,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        output_size = hidden_size * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.LayerNorm(output_size),
            nn.Dropout(dropout),
            nn.Linear(output_size, num_classes),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        if mask is None:
            lengths = torch.full(
                (x.size(0),), x.size(1), dtype=torch.long, device=x.device
            )
        else:
            lengths = mask.sum(dim=1).long().clamp(min=1)
        normalized = self.input_norm(x)
        packed = pack_padded_sequence(
            normalized,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (hidden, _) = self.lstm(packed)
        if self.bidirectional:
            representation = torch.cat((hidden[-2], hidden[-1]), dim=-1)
        else:
            representation = hidden[-1]
        return self.head(representation)
