"""Sentinel-1 loading for the S1/S2 fusion model (scaffold).

No real Sentinel-1 imagery exists in this repository yet. Sourcing it - a
per-parcel VV/VH time series aligned to the BreizhCrops (frh01..frh04) parcels,
via Google Earth Engine or Sentinel Hub - is the critical path and is tracked
separately. Until then the fusion pipeline runs end to end against the
placeholder / synthetic sources below.

S1 source contract
------------------
An "S1 source" is any object with::

    source.get(parcel_id: str) -> (s1_x, s1_doy)

where

  * ``s1_x``   - float32 tensor ``[T_s1, S1_BANDS]``; decibel-scaled backscatter,
                 channels ``(VV, VH, VH - VV)`` (provisional, see
                 :data:`model.fusion_classifier.S1_BANDS`);
  * ``s1_doy`` - int64 tensor ``[T_s1]`` with acquisition day-of-year in
                 ``1..366`` (``0`` reserved for padding, matching
                 :func:`data.dataset_loader.collate_with_doy`).

The S1 time base is independent of S2: the two streams are padded and masked
separately and only meet after each encoder has pooled its sequence.

TODO(s1-data): replace the placeholder with a real source backed by exported
GEE/Sentinel Hub patches (e.g. an ``.npz``/``.parquet`` keyed by parcel id).
"""

from __future__ import annotations

import hashlib
import warnings

import numpy as np
import torch
from torch.utils.data import Dataset

try:  # keep this module importable from either sys.path layout
    from model.fusion_classifier import S1_BANDS
except ModuleNotFoundError:  # pragma: no cover - fallback for odd import paths
    S1_BANDS = 3

S1_CHANNEL_NAMES = ("VV", "VH", "VH-VV")


# --------------------------------------------------------------------------- #
# S1 sources
# --------------------------------------------------------------------------- #
class PlaceholderS1Dataset:
    """Zero-valued S1 source. Every parcel returns an all-padding sequence.

    An all-zero ``s1_x`` with an all-zero ``s1_doy`` pools to a zero vector in
    :class:`~model.temporal_encoder.TemporalEncoder`, so a fusion model reading
    from this source behaves exactly like the S2-only temporal Transformer. Use
    it to smoke-test the fusion plumbing before real Sentinel-1 data lands.
    """

    def __init__(self, seq_len: int = 1, warn: bool = True):
        self.seq_len = int(seq_len)
        if warn:
            warnings.warn(
                "PlaceholderS1Dataset returns zero-filled Sentinel-1 sequences; "
                "fusion results with it are equivalent to the S2-only model.",
                stacklevel=2,
            )

    def get(self, parcel_id: str):  # noqa: ARG002 - id irrelevant for zeros
        s1_x = torch.zeros(self.seq_len, S1_BANDS, dtype=torch.float32)
        s1_doy = torch.zeros(self.seq_len, dtype=torch.long)
        return s1_x, s1_doy


class SyntheticS1Dataset:
    """Deterministic pseudo-random S1 source, seeded per parcel id.

    Not physically meaningful - it exists so tests and overfit sanity checks
    have a non-degenerate second modality. Values sit in a plausible decibel
    range for agricultural backscatter.
    """

    def __init__(
        self,
        min_obs: int = 8,
        max_obs: int = 20,
        base_seed: int = 0,
    ):
        if not 1 <= min_obs <= max_obs:
            raise ValueError("need 1 <= min_obs <= max_obs")
        self.min_obs = min_obs
        self.max_obs = max_obs
        self.base_seed = base_seed

    def _rng(self, parcel_id: str) -> np.random.Generator:
        key = f"{self.base_seed}:{parcel_id}".encode()
        digest = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")
        return np.random.default_rng(digest)

    def get(self, parcel_id: str):
        rng = self._rng(parcel_id)
        t = int(rng.integers(self.min_obs, self.max_obs + 1))
        doy = np.sort(rng.choice(np.arange(1, 367), size=t, replace=False))
        vv = rng.normal(-11.0, 3.0, size=t)
        vh = rng.normal(-17.0, 3.0, size=t)
        s1_x = np.stack([vv, vh, vh - vv], axis=1).astype(np.float32)
        return (
            torch.from_numpy(s1_x),
            torch.from_numpy(doy.astype(np.int64)),
        )


# --------------------------------------------------------------------------- #
# Pairing dataset + collate
# --------------------------------------------------------------------------- #
class FusionDataset(Dataset):
    """Pair a day-of-year BreizhCrops dataset with an S1 source, by parcel id.

    ``s2_dataset`` must be a BreizhCrops built with
    :func:`data.dataset_loader.full_sequence_transform_with_doy` (so each item is
    ``((s2_x, s2_doy), y, parcel_id)``). Items become::

        ((s2_x, s2_doy), (s1_x, s1_doy), y, parcel_id)
    """

    def __init__(self, s2_dataset, s1_source):
        self.s2_dataset = s2_dataset
        self.s1_source = s1_source

    def __len__(self) -> int:
        return len(self.s2_dataset)

    def __getitem__(self, index: int):
        (s2_x, s2_doy), y, parcel_id = self.s2_dataset[index]
        s1_x, s1_doy = self.s1_source.get(parcel_id)
        return (s2_x, s2_doy), (s1_x, s1_doy), y, parcel_id


def _pad_doy_stream(sequences, doys):
    """Zero-pad a reflectance stream and its day-of-year to a common length."""
    sequences = [torch.as_tensor(s, dtype=torch.float32) for s in sequences]
    doys = [torch.as_tensor(d, dtype=torch.long) for d in doys]
    x_padded = torch.nn.utils.rnn.pad_sequence(
        sequences, batch_first=True, padding_value=0.0
    )
    doy_padded = torch.nn.utils.rnn.pad_sequence(
        doys, batch_first=True, padding_value=0
    )
    return x_padded, doy_padded


def collate_fusion(batch):
    """Collate ``((s2_x, s2_doy), (s1_x, s1_doy), y, id)`` samples.

    The S2 and S1 streams are padded independently. Returns
    ``(s2_x, s2_doy, s1_x, s1_doy, y, ids)``.
    """
    s2_pairs, s1_pairs, labels, parcel_ids = zip(*batch)
    s2_x, s2_doy = _pad_doy_stream(*zip(*s2_pairs))
    s1_x, s1_doy = _pad_doy_stream(*zip(*s1_pairs))
    y = torch.as_tensor(labels, dtype=torch.long)
    return s2_x, s2_doy, s1_x, s1_doy, y, list(parcel_ids)
