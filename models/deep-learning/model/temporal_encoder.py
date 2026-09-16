"""Shared temporal encoder for the crop-classification models.

``TemporalEncoder`` turns a padded satellite time series ``[B, T, num_bands]``
plus its acquisition day-of-year ``[B, T]`` into a single pooled representation
``[B, n_embed]``. It is the common building block for:

* :class:`~model.temporal_classifier.TemporalCropClassifier` (single modality)
* :class:`~model.fusion_classifier.DualBranchCropClassifier` (one encoder per
  modality for Sentinel-1 + Sentinel-2 fusion)

Compared with :class:`~model.classifier.CropClassifier` it adds an input
``LayerNorm`` (the LSTM baseline normalises its input and the Transformer did
not) and replaces index positions with a day-of-year embedding.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from model.temporal_encoding import DateEmbedding
from model.transformer_block import TransformerBlock


def _valid_mask(x: torch.Tensor) -> torch.Tensor:
    """Bool mask ``[B, T]`` – ``True`` where a time step carries real data."""
    return x.abs().sum(dim=-1).ne(0)


class TemporalEncoder(nn.Module):
    def __init__(
        self,
        num_bands: int,
        n_embed: int,
        num_heads: int,
        num_layers: int,
        dropout: float = 0.1,
        date_embedding: str = "learned",
        input_norm: str = "layer",
    ):
        super().__init__()
        if input_norm not in ("layer", "none"):
            raise ValueError(f"Unknown input_norm: {input_norm!r}")
        # "layer" normalises across channels at each timestep. That suits the 13
        # Sentinel-2 bands, but it would erase the absolute backscatter level of a
        # 3-channel Sentinel-1 series - and that level rising and falling over the
        # season IS the phenology signal. Sentinel-1 therefore uses "none" and is
        # standardised per channel in the dataset instead.
        self.input_norm = nn.LayerNorm(num_bands) if input_norm == "layer" else nn.Identity()
        self.input_proj = nn.Linear(num_bands, n_embed)
        self.date_enc = DateEmbedding(n_embed, mode=date_embedding)
        self.emb_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(n_embed, num_heads, dropout) for _ in range(num_layers)]
        )
        self.ln_final = nn.LayerNorm(n_embed)

    def forward(
        self,
        x: torch.Tensor,
        doy: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if mask is None:
            mask = doy.ne(0)
        mask = mask.to(dtype=x.dtype)

        h = self.input_norm(x)
        h = self.input_proj(h) + self.date_enc(doy)
        h = self.emb_dropout(h)

        # Never send fully padded rows through attention: masked softmax has no
        # finite distribution for such rows and can create NaN gradients even
        # if the eventual forward output is replaced with zero.
        has_valid = mask.bool().any(dim=1)
        output = h.new_zeros((h.size(0), h.size(-1)))
        if not has_valid.any():
            return output
        h = h[has_valid]
        mask = mask[has_valid]

        attn_mask = mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, T] for Head
        for block in self.blocks:
            h = block(h, attn_mask)
        h = self.ln_final(h)

        weights = mask.unsqueeze(-1)
        pooled = (h * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1e-9)

        output[has_valid] = pooled
        return output
