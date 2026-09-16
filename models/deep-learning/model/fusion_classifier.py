"""Two-branch Sentinel-1 + Sentinel-2 fusion classifier (scaffold).

``DualBranchCropClassifier`` runs one :class:`~model.temporal_encoder.TemporalEncoder`
per modality and fuses the two pooled representations before a small MLP head.

Design notes
------------
* **Additive / inert until real S1 data exists.** ``forward`` accepts the S2
  stream alone; when the S1 arguments are ``None`` the S1 branch is skipped and
  replaced by a zero vector, so an untrained/absent S1 modality contributes
  nothing. Combined with the encoder's masked-mean pooling (a fully padded
  sequence pools to exactly zero regardless of the trained weights), this makes

      model(s2_x, s2_doy, s2_mask)                       # S1 omitted
      model(s2_x, s2_doy, s2_mask, s1_zeros, 0, 0)       # S1 present but empty

  produce identical logits. That invariance is what lets the fusion model be
  trained/evaluated against :class:`data.s1_loader.PlaceholderS1Dataset` before
  any real Sentinel-1 imagery is available.
* Checkpoints are tagged ``metadata["model_type"] = "fusion"``.
* ``S1_BANDS`` is the assumed Sentinel-1 channel count: VV, VH, VH-VV in dB
  (revisit when the real data contract is known).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from model.temporal_encoder import TemporalEncoder

# Sentinel-2 keeps the 13 L1C reflectance bands; Sentinel-1 is assumed to be
# VV, VH and the VH-VV ratio expressed in decibels. Both are provisional.
S2_BANDS = 13
S1_BANDS = 3

FUSION_MODES = ("concat", "gated")


class DualBranchCropClassifier(nn.Module):
    def __init__(
        self,
        num_classes: int,
        n_embed: int,
        num_heads: int,
        num_layers: int,
        s2_bands: int = S2_BANDS,
        s1_bands: int = S1_BANDS,
        dropout: float = 0.1,
        date_embedding: str = "learned",
        fusion: str = "concat",
        modality_dropout: float = 0.0,
        head_hidden: int | None = None,
    ):
        super().__init__()
        if fusion not in FUSION_MODES:
            raise ValueError(f"Unknown fusion mode: {fusion!r}; use one of {FUSION_MODES}")
        if not 0.0 <= modality_dropout < 1.0:
            raise ValueError("modality_dropout must be in [0, 1)")

        self.fusion = fusion
        self.modality_dropout = modality_dropout
        self.n_embed = n_embed

        encoder_kwargs = dict(
            n_embed=n_embed,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
            date_embedding=date_embedding,
        )
        self.s2_encoder = TemporalEncoder(
            num_bands=s2_bands, input_norm="layer", **encoder_kwargs
        )
        self.s1_encoder = TemporalEncoder(
            num_bands=s1_bands, input_norm="none", **encoder_kwargs
        )

        if fusion == "gated":
            self.gate = nn.Linear(2 * n_embed, n_embed)
            fused_dim = n_embed
        else:
            fused_dim = 2 * n_embed

        hidden = head_hidden or n_embed
        self.fusion_norm = nn.LayerNorm(fused_dim)
        self.head = nn.Sequential(
            nn.Linear(fused_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def _fuse(self, s2_repr: torch.Tensor, s1_repr: torch.Tensor) -> torch.Tensor:
        if self.fusion == "gated":
            gate = torch.sigmoid(self.gate(torch.cat([s2_repr, s1_repr], dim=-1)))
            return gate * s2_repr + (1.0 - gate) * s1_repr
        return torch.cat([s2_repr, s1_repr], dim=-1)

    def forward(
        self,
        s2_x: torch.Tensor,
        s2_doy: torch.Tensor,
        s2_mask: torch.Tensor | None = None,
        s1_x: torch.Tensor | None = None,
        s1_doy: torch.Tensor | None = None,
        s1_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        s2_repr = self.s2_encoder(s2_x, s2_doy, s2_mask)

        if s1_x is None:
            s1_repr = s2_repr.new_zeros(s2_repr.shape)
        else:
            s1_repr = self.s1_encoder(s1_x, s1_doy, s1_mask)
            if self.training and self.modality_dropout > 0.0:
                drop = torch.rand(
                    s1_repr.size(0), 1, device=s1_repr.device
                ) < self.modality_dropout
                s1_repr = s1_repr.masked_fill(drop, 0.0)

        fused = self.fusion_norm(self._fuse(s2_repr, s1_repr))
        return self.head(fused)
