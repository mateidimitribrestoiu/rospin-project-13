"""Evaluate retained final-refit models with partial-season Sentinel-2 data.

The models remain frozen. For every parcel and requested fraction, only the
earliest ``ceil(fraction * observation_count)`` acquisitions are exposed.
Neural models receive a truncated variable-length sequence. The paper-aligned
Random Forest receives its normal 71 x 13 grid rebuilt from the available
cloud-free prefix only; acquisitions after the cutoff are never inspected.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset_loader import (  # noqa: E402
    BENCHMARK_RF_GRID_FREQUENCY_DAYS,
    BENCHMARK_RF_GRID_SIZE,
    BENCHMARK_RF_GRID_START,
    L1C_DATE_INDEX,
    L1C_QA60_INDEX,
    NUM_BANDS,
    make_dataset,
)
from utils.evaluate import (  # noqa: E402
    calculate_metrics,
    compatible_sequence_input,
    get_class_names,
    load_baseline,
    load_sequence_model,
    load_transformer,
    resolve_device,
)

DEFAULT_FRACTIONS = tuple(round(value / 10, 1) for value in range(1, 11))
DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "results"
    / "sentinel-2-breizh-crops"
    / "04-final-refit-early-season"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate frozen final refits on partial-season FRH04 data."
    )
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--test-region", default="frh04")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=("random-forest", "transformer", "lstm"),
        default=("transformer", "lstm"),
    )
    parser.add_argument(
        "--random-forest-model",
        default=str(PROJECT_ROOT / "models" / "rf_published_final_refit.pkl"),
    )
    parser.add_argument(
        "--transformer-model",
        default=str(
            PROJECT_ROOT
            / "models"
            / "deep-learning"
            / "checkpoints"
            / "transformer_tuned_final_refit.pt"
        ),
    )
    parser.add_argument(
        "--lstm-model",
        default=str(
            PROJECT_ROOT
            / "models"
            / "deep-learning"
            / "checkpoints"
            / "lstm_proven_final_refit.pt"
        ),
    )
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--fractions", nargs="+", type=float, default=DEFAULT_FRACTIONS)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--append",
        action="store_true",
        help="Merge selected models into an existing output directory.",
    )
    return parser.parse_args()


def validate_fractions(fractions) -> tuple[float, ...]:
    values = tuple(sorted(set(float(value) for value in fractions)))
    if not values or values[0] <= 0 or values[-1] > 1:
        raise ValueError("Fractions must be unique values in the interval (0, 1].")
    return values


def raw_l1c_transform(x):
    """Preserve reflectance, QA60, and acquisition dates for causal cutoffs."""
    return np.asarray(x)


def raw_collate(batch):
    sequences, labels, parcel_ids = zip(*batch)
    return list(sequences), torch.as_tensor(labels, dtype=torch.long), list(parcel_ids)


def prefix_length(observation_count: int, fraction: float) -> int:
    if observation_count < 1:
        raise ValueError("Every parcel must contain at least one observation.")
    return max(1, math.ceil(fraction * observation_count))


def neural_prefix_batch(raw_sequences, fraction: float) -> torch.Tensor:
    sequences = []
    for raw in raw_sequences:
        array = np.asarray(raw)
        keep = prefix_length(len(array), fraction)
        reflectance = array[:keep, :NUM_BANDS].astype(np.float32, copy=False) * 1e-4
        sequences.append(torch.from_numpy(reflectance))
    return pad_sequence(sequences, batch_first=True, padding_value=0.0)


def causal_benchmark_rf_features(raw, fraction: float):
    """Build one RF vector without reading acquisitions after the cutoff.

    Normal operation uses cloud-free finite observations. An early prefix can
    contain none, even when the full parcel is valid. In that case, the first
    finite prefix observation is used as a documented cloudy fallback. A
    single usable observation is carried across the grid. ``np.interp`` then
    uses only prefix values and carries the last known value into future grid
    dates, so later acquisitions cannot leak into an earlier fraction.
    """
    array = np.asarray(raw)
    if array.ndim != 2 or array.shape[1] <= L1C_DATE_INDEX:
        raise ValueError("Expected raw BreizhCrops L1C arrays with 17 columns.")
    keep = prefix_length(len(array), fraction)
    prefix = array[:keep]
    dates = prefix[:, L1C_DATE_INDEX].astype("datetime64[ns]")
    reflectance = prefix[:, :NUM_BANDS].astype(np.float64, copy=False)
    finite = np.isfinite(reflectance).all(axis=1) & ~np.isnat(dates)
    usable = finite & (prefix[:, L1C_QA60_INDEX] == 0)
    fallback = False
    if not usable.any():
        usable = finite
        fallback = True
    if not usable.any():
        raise ValueError("Prefix contains no finite dated Sentinel-2 observation.")

    source_days = dates[usable].astype("datetime64[D]").astype(np.int64)
    source_values = reflectance[usable]
    order = np.argsort(source_days, kind="stable")
    source_days = source_days[order]
    source_values = source_values[order]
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
    interpolated = np.empty((BENCHMARK_RF_GRID_SIZE, NUM_BANDS), dtype=np.float32)
    for band in range(NUM_BANDS):
        interpolated[:, band] = np.interp(
            target_days, source_days, source_values[:, band]
        ).astype(np.float32)
    interpolated *= 1e-4
    return interpolated.reshape(-1), fallback


def first_fraction_reaching(rows, metric: str, target_ratio: float):
    full_value = rows[-1][metric]
    target = target_ratio * full_value
    for row in rows:
        if row[metric] >= target:
            return {
                "fraction": row["season_fraction"],
                "value": row[metric],
                "target": target,
                "target_ratio": target_ratio,
            }
    return None


def plot_metric(table, metric: str, output_path: Path):
    figure, axis = plt.subplots(figsize=(9, 6))
    for model_name, group in table.groupby("model"):
        group = group.sort_values("season_fraction")
        axis.plot(
            group["season_fraction"] * 100,
            group[metric] * 100,
            marker="o",
            label=model_name.replace("_", " ").replace("-", " ").title(),
        )
    axis.set(
        xlabel="Available observations (%)",
        ylabel=metric.replace("_", " ").title() + " (%)",
        title=f"Final-refit early-season {metric.replace('_', ' ')}",
    )
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def merge_rows(path: Path, new_rows, selected_models, append: bool):
    new_table = pd.DataFrame(new_rows)
    if append and path.exists():
        existing = pd.read_csv(path)
        existing = existing[~existing["model"].isin(selected_models)]
        new_table = pd.concat([existing, new_table], ignore_index=True)
    return new_table.sort_values(["model", "season_fraction"]).reset_index(drop=True)


def main():
    args = parse_args()
    fractions = validate_fractions(args.fractions)
    device = resolve_device(args.device)
    selected_models = tuple(dict.fromkeys(args.models))
    sequence_models = {}
    model_metadata = {}
    random_forest = None

    if "transformer" in selected_models:
        print(f"Loading Transformer from {args.transformer_model} on {device}")
        model, metadata, config = load_transformer(args.transformer_model, device)
        sequence_models["transformer"] = model
        model_metadata["transformer"] = {**metadata, "config": config}
    if "lstm" in selected_models:
        print(f"Loading LSTM from {args.lstm_model} on {device}")
        model, metadata, config = load_sequence_model(args.lstm_model, device)
        if metadata.get("model_type") != "lstm":
            raise ValueError(f"Expected an LSTM checkpoint at {args.lstm_model}")
        sequence_models["lstm"] = model
        model_metadata["lstm"] = {**metadata, "config": config}
    if "random-forest" in selected_models:
        print(f"Loading Random Forest from {args.random_forest_model}")
        random_forest, metadata = load_baseline(args.random_forest_model)
        if getattr(random_forest, "n_features_in_", None) != 923:
            raise ValueError("Expected the paper-aligned 923-feature Random Forest.")
        model_metadata["random-forest"] = metadata

    dataset = make_dataset(args.test_region, args.data_root, transform=raw_l1c_transform)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=raw_collate,
    )
    class_names = get_class_names(dataset)
    labels = []
    predictions = {
        model_name: [[] for _ in fractions] for model_name in selected_models
    }
    rf_cloudy_fallbacks = [0 for _ in fractions]

    with torch.inference_mode():
        progress = tqdm(loader, desc="Final-refit early-season", unit="batch")
        for batch_index, (raw_sequences, y_batch, _) in enumerate(progress):
            if args.max_batches is not None and batch_index >= args.max_batches:
                break
            labels.append(y_batch.numpy())
            for fraction_index, fraction in enumerate(fractions):
                if sequence_models:
                    x_batch = neural_prefix_batch(raw_sequences, fraction).to(device)
                    for model_name, model in sequence_models.items():
                        model_x, model_mask = compatible_sequence_input(model, x_batch)
                        y_pred = model(model_x, model_mask).argmax(dim=-1)
                        predictions[model_name][fraction_index].append(
                            y_pred.cpu().numpy()
                        )
                if random_forest is not None:
                    feature_rows = []
                    for raw in raw_sequences:
                        features, fallback = causal_benchmark_rf_features(raw, fraction)
                        feature_rows.append(features)
                        rf_cloudy_fallbacks[fraction_index] += int(fallback)
                    predictions["random-forest"][fraction_index].append(
                        random_forest.predict(np.stack(feature_rows))
                    )

    if not labels:
        raise ValueError("Evaluation produced no batches.")
    y_true = np.concatenate(labels)
    metric_rows, class_rows, thresholds = [], [], {}
    for model_name, fraction_parts in predictions.items():
        model_rows = []
        for fraction, parts in zip(fractions, fraction_parts):
            y_pred = np.concatenate(parts)
            metrics, per_class, _ = calculate_metrics(y_true, y_pred, class_names)
            row = {"model": model_name, "season_fraction": fraction, **metrics}
            model_rows.append(row)
            metric_rows.append(row)
            for record in per_class.to_dict(orient="records"):
                class_rows.append(
                    {"model": model_name, "season_fraction": fraction, **record}
                )
        thresholds[model_name] = {
            f"{metric}_{int(ratio * 100)}_percent": first_fraction_reaching(
                model_rows, metric, ratio
            )
            for metric in ("accuracy", "macro_f1", "weighted_f1")
            for ratio in (0.8, 0.9, 0.95)
        }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics_by_fraction.csv"
    classes_path = output_dir / "per_class_metrics_by_fraction.csv"
    metrics_table = merge_rows(
        metrics_path, metric_rows, selected_models, args.append
    )
    class_table = merge_rows(classes_path, class_rows, selected_models, args.append)
    metrics_table.to_csv(metrics_path, index=False)
    class_table.to_csv(classes_path, index=False)
    for metric in ("accuracy", "macro_f1", "weighted_f1"):
        plot_metric(metrics_table, metric, output_dir / f"{metric}_by_fraction.png")

    summary_path = output_dir / "summary.json"
    previous = {}
    if args.append and summary_path.exists():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
    combined_metadata = previous.get("model_metadata", {})
    combined_metadata.update(model_metadata)
    combined_thresholds = previous.get("thresholds", {})
    combined_thresholds.update(thresholds)
    preprocessing = previous.get("preprocessing", {})
    if random_forest is not None:
        preprocessing["random-forest"] = {
            "method": "causal cloud-free five-day interpolation from prefix only",
            "future_grid_fill": "carry last available prefix observation",
            "zero_cloud_free_prefix_fallback_counts": {
                str(fraction): count
                for fraction, count in zip(fractions, rf_cloudy_fallbacks)
            },
        }
    summary = {
        "evaluation": {
            "region": args.test_region,
            "held_out": True,
            "sample_count": int(len(y_true)),
            "fractions": list(fractions),
            "max_batches": args.max_batches,
            "method": "retain first ceil(fraction * chronological observations)",
            "retraining": False,
            "class_names": class_names,
        },
        "model_metadata": combined_metadata,
        "preprocessing": preprocessing,
        "thresholds": combined_thresholds,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(metrics_table.to_string(index=False))
    print(f"Saved early-season artifacts to {output_dir}")


if __name__ == "__main__":
    main()
