"""Single-modality crop classifier built on :class:`TemporalEncoder`.

This is the improved Sentinel-2 Transformer: same encoder-only, bidirectional,
masked-mean-pooled design as :class:`~model.classifier.CropClassifier`, but with
an input ``LayerNorm`` and a day-of-year temporal embedding. Checkpoints are
tagged ``metadata["model_type"] = "temporal_transformer"``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from model.temporal_encoder import TemporalEncoder


class TemporalCropClassifier(nn.Module):
    def __init__(
        self,
        num_bands: int,
        num_classes: int,
        n_embed: int,
        num_heads: int,
        num_layers: int,
        dropout: float = 0.1,
        date_embedding: str = "learned",
        input_norm: str = "layer",
    ):
        super().__init__()
        self.encoder = TemporalEncoder(
            num_bands=num_bands,
            n_embed=n_embed,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
            date_embedding=date_embedding,
            input_norm=input_norm,
        )
        self.head = nn.Linear(n_embed, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        doy: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pooled = self.encoder(x, doy, mask)
        return self.head(pooled)
