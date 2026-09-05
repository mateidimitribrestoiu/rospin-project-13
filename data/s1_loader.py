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
from collections.abc import Sequence
from pathlib import Path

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


# --------------------------------------------------------------------------- #
# Real Sentinel-1 data: the .npz files written by stretch_goal/build_s1_dataset.py
#
# These mirror the day-of-year Sentinel-2 path in data/dataset_loader.py closely
# enough that models/deep-learning/train_temporal.py can train on Sentinel-1 by
# swapping only the dataloader factory: batches are the same
# ``(x, doy, y, ids)`` 4-tuple, just with 3 channels instead of 13.
# --------------------------------------------------------------------------- #
import pandas as pd  # noqa: E402
from torch.utils.data import ConcatDataset, DataLoader  # noqa: E402

from data.dataset_loader import collate_with_doy  # noqa: E402

S1_NUM_BANDS = 3
NUM_CLASSES = 9

# BreizhCrops class names in classid order, so the Sentinel-1 datasets expose the
# same (classid, classname) metadata the evaluators read off a BreizhCrops index.
CLASS_NAMES = [
    "barley", "wheat", "rapeseed", "corn", "sunflower",
    "orchards", "nuts", "permanent meadows", "temporary meadows",
]

# Per-channel standardisation for (VV, VH, VH-VV) in dB, from the observed range
# of the extracted data. Applied in the dataset because the Sentinel-1 encoder
# runs with input_norm="none": a LayerNorm across only three channels would
# remove the absolute backscatter level, which is the phenology signal.
S1_CHANNEL_MEAN = np.array([-13.5, -20.5, -7.0], dtype=np.float32)
S1_CHANNEL_STD = np.array([3.5, 3.5, 2.5], dtype=np.float32)


class S1RegionDataset(Dataset):
    """One region's Sentinel-1 series, loaded from ``s1_<region>.npz``.

    Items are ``((s1_x[T, 3], s1_doy[T]), classid, parcel_id)`` - the same shape
    :func:`data.dataset_loader.collate_with_doy` expects. Channels are
    ``(VV, VH, VH - VV)`` in dB.

    It also exposes ``nclasses``, ``maxseqlength`` and ``index`` so the existing
    training helpers (``class_weights``, the preload path) work unchanged.
    """

    def __init__(self, path: str | Path, region: str | None = None,
                 standardise: bool = True):
        data = np.load(Path(path))
        self.standardise = standardise
        self.ids = data["ids"]
        self.classids = data["classids"]
        self.offsets = data["offsets"]
        self.doy = data["doy"]
        self.vv = data["vv"]
        self.vh = data["vh"]
        self.region = region or Path(path).stem.replace("s1_", "")

        lengths = np.diff(self.offsets)
        self.maxseqlength = int(lengths.max())
        self.nclasses = NUM_CLASSES
        self.index = pd.DataFrame(
            {
                "id": self.ids,
                "classid": self.classids,
                "classname": [CLASS_NAMES[c] for c in self.classids],
                "region": self.region,
                "sequencelength": lengths,
            }
        )

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        lo, hi = self.offsets[i], self.offsets[i + 1]
        vv = self.vv[lo:hi]
        vh = self.vh[lo:hi]
        x = np.stack([vv, vh, vh - vv], axis=1)
        if self.standardise:
            x = (x - S1_CHANNEL_MEAN) / S1_CHANNEL_STD
        doy = torch.from_numpy(self.doy[lo:hi].astype(np.int64))
        return (torch.from_numpy(x), doy), int(self.classids[i]), str(self.ids[i])


def make_s1_dataset(regions: Sequence[str], root: str) -> Dataset:
    """One region, or several concatenated with BreizhCrops-like metadata."""
    if not regions:
        raise ValueError("At least one region is required.")
    datasets = [
        S1RegionDataset(Path(root) / f"s1_{region}.npz", region) for region in regions
    ]
    if len(datasets) == 1:
        return datasets[0]
    combined = ConcatDataset(datasets)
    combined.nclasses = NUM_CLASSES
    combined.maxseqlength = max(d.maxseqlength for d in datasets)
    combined.index = pd.concat([d.index for d in datasets], ignore_index=True)
    combined.regions = list(regions)
    return combined


def make_s1_dataloader(
    dataset,
    batch_size: int = 256,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    prefetch_factor: int = 2,
) -> DataLoader:
    generator = torch.Generator().manual_seed(42)
    options = {}
    if num_workers > 0:
        options.update(persistent_workers=True, prefetch_factor=prefetch_factor)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_with_doy,
        num_workers=num_workers,
        generator=generator,
        pin_memory=pin_memory,
        **options,
    )


def get_regional_dataloaders_s1(
    train_regions: Sequence[str],
    val_region: str,
    root: str,
    batch_size: int = 256,
    num_workers: int = 0,
    pin_memory: bool = False,
    prefetch_factor: int = 2,
):
    """Sentinel-1 counterpart of ``get_regional_dataloaders_doy``.

    ``root`` is the directory holding the ``s1_<region>.npz`` files.
    """
    train_loader = make_s1_dataloader(
        make_s1_dataset(train_regions, root),
        batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=pin_memory, prefetch_factor=prefetch_factor,
    )
    val_loader = make_s1_dataloader(
        make_s1_dataset([val_region], root),
        batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=pin_memory, prefetch_factor=prefetch_factor,
    )
    return train_loader, val_loader


def get_evaluation_dataloader_s1(
    root: str,
    region: str,
    batch_size: int = 256,
    num_workers: int = 0,
) -> DataLoader:
    """Deterministic Sentinel-1 loader for a held-out evaluation region."""
    return make_s1_dataloader(
        make_s1_dataset([region], root),
        batch_size=batch_size, shuffle=False, num_workers=num_workers,
    )
