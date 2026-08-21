"""BreizhCrops data loading shared by training and evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Callable

import numpy as np
import pandas as pd
import torch
from breizhcrops import BreizhCrops
from torch.utils.data import ConcatDataset, DataLoader


REGIONS = {"train": "frh01", "val": "frh02", "test": "frh03"}
NUM_BANDS = 13
BENCHMARK_RF_GRID_SIZE = 71
BENCHMARK_RF_GRID_START = "2017-01-06"
BENCHMARK_RF_GRID_FREQUENCY_DAYS = 5

# Raw BreizhCrops L1C arrays contain the 13 reflectance bands followed by
# QA10, QA20, QA60, and the acquisition timestamp (doa).
L1C_QA60_INDEX = 15
L1C_DATE_INDEX = 16


def full_sequence_transform(x: np.ndarray) -> torch.Tensor:
    """Return all 13 L1C reflectance bands in acquisition order.

    The package default randomly resamples every parcel to 45 observations. That
    is useful as training augmentation, but makes validation non-deterministic
    and prevents a faithful early-season experiment.
    """
    selected = np.arange(13)
    reflectance = x[:, selected].astype(np.float32, copy=False) * 1e-4
    return torch.from_numpy(reflectance)


def benchmark_rf_transform(x: np.ndarray) -> torch.Tensor:
    """Build the 923-feature Random Forest input described in the paper.

    The published BreizhCrops RF linearly interpolates cloud-free L1C
    reflectances on 71 dates separated by five days, then flattens the
    resulting 71 x 13 grid. The archived paper does not state its two endpoint
    dates. We use the 71 interior points of a full-year five-day grid
    (2017-01-06 through 2017-12-22), which avoids extrapolating to January 1 or
    December 27 for the observed 2017 acquisition range.
    """
    raw = np.asarray(x)
    if raw.ndim != 2 or raw.shape[1] <= L1C_DATE_INDEX:
        raise ValueError(
            "Benchmark RF preprocessing requires raw L1C arrays with 17 columns."
        )

    dates = raw[:, L1C_DATE_INDEX].astype("datetime64[ns]")
    reflectance = raw[:, :NUM_BANDS].astype(np.float64, copy=False)
    cloud_free = raw[:, L1C_QA60_INDEX] == 0
    finite = np.isfinite(reflectance).all(axis=1) & ~np.isnat(dates)
    usable = cloud_free & finite
    if usable.sum() < 2:
        raise ValueError(
            "Benchmark RF interpolation requires at least two cloud-free observations."
        )

    source_days = dates[usable].astype("datetime64[D]").astype(np.int64)
    source_values = reflectance[usable]
    order = np.argsort(source_days, kind="stable")
    source_days = source_days[order]
    source_values = source_values[order]

    # Defensive support for duplicate acquisition dates.
    unique_days, inverse = np.unique(source_days, return_inverse=True)
    if len(unique_days) != len(source_days):
        totals = np.zeros((len(unique_days), NUM_BANDS), dtype=np.float64)
        counts = np.zeros(len(unique_days), dtype=np.int64)
        np.add.at(totals, inverse, source_values)
        np.add.at(counts, inverse, 1)
        source_days = unique_days
        source_values = totals / counts[:, None]

    grid_start = np.datetime64(BENCHMARK_RF_GRID_START, "D").astype(np.int64)
    target_days = grid_start + (
        np.arange(BENCHMARK_RF_GRID_SIZE) * BENCHMARK_RF_GRID_FREQUENCY_DAYS
    )
    interpolated = np.empty(
        (BENCHMARK_RF_GRID_SIZE, NUM_BANDS), dtype=np.float32
    )
    for band in range(NUM_BANDS):
        interpolated[:, band] = np.interp(
            target_days, source_days, source_values[:, band]
        ).astype(np.float32)

    interpolated *= 1e-4
    return torch.from_numpy(interpolated.reshape(-1))


def collate_variable_sequences(batch):
    sequences, labels, parcel_ids = zip(*batch)
    sequences = [torch.as_tensor(x, dtype=torch.float32) for x in sequences]
    x_padded = torch.nn.utils.rnn.pad_sequence(
        sequences, batch_first=True, padding_value=0.0
    )
    y = torch.as_tensor(labels, dtype=torch.long)
    return x_padded, y, list(parcel_ids)


def make_dataset(
    region: str,
    root: str = "./data",
    transform: Callable[[np.ndarray], torch.Tensor] = full_sequence_transform,
) -> BreizhCrops:
    return BreizhCrops(
        region=region,
        root=root,
        year=2017,
        level="L1C",
        transform=transform,
    )


def make_multi_region_dataset(
    regions: Sequence[str],
    root: str = "./data",
    transform: Callable[[np.ndarray], torch.Tensor] = full_sequence_transform,
):
    """Combine regional datasets while preserving BreizhCrops metadata."""
    if not regions:
        raise ValueError("At least one region is required.")
    datasets = [make_dataset(region, root, transform) for region in regions]
    if len(datasets) == 1:
        return datasets[0]
    nclasses = {dataset.nclasses for dataset in datasets}
    if len(nclasses) != 1:
        raise ValueError(f"Regional class counts do not match: {nclasses}")
    combined = ConcatDataset(datasets)
    combined.nclasses = datasets[0].nclasses
    combined.maxseqlength = max(dataset.maxseqlength for dataset in datasets)
    combined.index = pd.concat(
        [dataset.index for dataset in datasets], ignore_index=True
    )
    combined.regions = list(regions)
    return combined


def make_dataset_dataloader(
    dataset,
    batch_size: int = 64,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    prefetch_factor: int = 2,
) -> DataLoader:
    generator = torch.Generator().manual_seed(42)
    options = {}
    if num_workers > 0:
        options.update(
            persistent_workers=True,
            prefetch_factor=prefetch_factor,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_variable_sequences,
        num_workers=num_workers,
        generator=generator,
        pin_memory=pin_memory,
        **options,
    )


def make_dataloader(
    region: str,
    root: str = "./data",
    batch_size: int = 64,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    prefetch_factor: int = 2,
) -> DataLoader:
    dataset = make_dataset(region=region, root=root)
    return make_dataset_dataloader(
        dataset, batch_size, shuffle, num_workers, pin_memory, prefetch_factor
    )


def make_multi_region_dataloader(
    regions: Sequence[str],
    root: str = "./data",
    batch_size: int = 64,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    prefetch_factor: int = 2,
) -> DataLoader:
    dataset = make_multi_region_dataset(regions, root=root)
    return make_dataset_dataloader(
        dataset, batch_size, shuffle, num_workers, pin_memory, prefetch_factor
    )


def get_regional_dataloaders(
    train_regions: Sequence[str],
    val_region: str,
    root: str = "./data",
    batch_size: int = 32,
    num_workers: int = 0,
    pin_memory: bool = False,
    prefetch_factor: int = 2,
):
    train_loader = make_multi_region_dataloader(
        train_regions,
        root=root,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor,
    )
    val_loader = make_dataloader(
        val_region,
        root=root,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor,
    )
    return train_loader, val_loader


def get_breizhcrops_dataloaders(
    train_region: str = REGIONS["train"],
    val_region: str = REGIONS["val"],
    root: str = "./data",
    batch_size: int = 32,
    num_workers: int = 0,
):
    train_loader = make_dataloader(
        train_region, root, batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = make_dataloader(
        val_region, root, batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, val_loader


def get_evaluation_dataloader(
    root: str = "./data",
    batch_size: int = 64,
    num_workers: int = 0,
    region: str = REGIONS["test"],
) -> DataLoader:
    """Return a deterministic loader for a held-out evaluation region."""
    return make_dataloader(
        region, root, batch_size, shuffle=False, num_workers=num_workers
    )


def valid_timestep_mask(x_batch: torch.Tensor) -> torch.Tensor:
    return x_batch.abs().sum(dim=-1).ne(0)


def temporal_mean_features(x_batch: torch.Tensor) -> torch.Tensor:
    """Compute per-band means without including zero-padding."""
    mask = valid_timestep_mask(x_batch).unsqueeze(-1)
    counts = mask.sum(dim=1).clamp(min=1)
    return (x_batch * mask).sum(dim=1) / counts


def get_numpy_data_from_loader(dataloader, max_batches=None):
    features, labels, parcel_ids = [], [], []
    for index, (x_batch, y_batch, ids) in enumerate(dataloader):
        if max_batches is not None and index >= max_batches:
            break
        features.append(temporal_mean_features(x_batch).numpy())
        labels.append(y_batch.numpy())
        parcel_ids.extend(ids)

    if not features:
        raise ValueError("The dataloader produced no batches.")
    return np.concatenate(features), np.concatenate(labels), parcel_ids


if __name__ == "__main__":
    train_loader, val_loader = get_breizhcrops_dataloaders(batch_size=16)
    x_batch, y_batch, ids = next(iter(train_loader))
    print("train batch:", x_batch.shape, y_batch.shape, len(ids))
    print("validation parcels:", len(val_loader.dataset))
