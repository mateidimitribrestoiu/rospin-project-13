"""Day-of-year temporal encodings for irregularly sampled satellite series.

The original :class:`~model.positional_encoding.PositionalEncoding` embeds the
*index* of an observation (0, 1, 2, ...). Sentinel time series are sampled
irregularly, so two parcels with the same number of observations can span very
different parts of the season. Encoding the acquisition **day of year** instead
gives the model the real temporal position of every observation.

Day-of-year values are integers in ``1..366``; ``0`` is reserved for padded
time steps and always maps to a zero vector.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

MAX_DOY = 366


class DateEmbedding(nn.Module):
    """Map integer day-of-year ``[B, T]`` to embeddings ``[B, T, n_embed]``.

    Parameters
    ----------
    n_embed:
        Output dimension, matching the model's embedding size.
    mode:
        ``"learned"`` uses an ``nn.Embedding`` table with ``padding_idx=0``.
        ``"sinusoidal"`` uses fixed sinusoids of the day-of-year, with the
        padding row zeroed.
    """

    def __init__(self, n_embed: int, mode: str = "learned"):
        super().__init__()
        if mode not in ("learned", "sinusoidal"):
            raise ValueError(f"Unknown date embedding mode: {mode!r}")
        self.mode = mode
        self.n_embed = n_embed

        if mode == "learned":
            self.embedding = nn.Embedding(MAX_DOY + 1, n_embed, padding_idx=0)
        else:
            if n_embed % 2 != 0:
                raise ValueError("sinusoidal date embedding needs an even n_embed")
            table = torch.zeros(MAX_DOY + 1, n_embed)
            position = torch.arange(1, MAX_DOY + 1, dtype=torch.float32).unsqueeze(1)
            div_term = torch.exp(
                torch.arange(0, n_embed, 2, dtype=torch.float32)
                * (-math.log(10000.0) / n_embed)
            )
            table[1:, 0::2] = torch.sin(position * div_term)
            table[1:, 1::2] = torch.cos(position * div_term)
            self.register_buffer("table", table)

    def forward(self, doy: torch.Tensor) -> torch.Tensor:
        if doy.dtype != torch.long:
            doy = doy.long()
        doy = doy.clamp(min=0, max=MAX_DOY)
        if self.mode == "learned":
            return self.embedding(doy)
        return self.table[doy]
