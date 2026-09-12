"""Evaluate both crop classifiers at fractions of available observations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset_loader import get_evaluation_dataloader, valid_timestep_mask  # noqa: E402
from utils.evaluate import (  # noqa: E402
    DEFAULT_RF_MODEL,
    DEFAULT_TRANSFORMER_MODEL,
    calculate_metrics,
    compatible_sequence_input,
    get_class_names,
    load_baseline,
    load_sequence_model,
    load_transformer,
    resolve_device,
)


DEFAULT_FRACTIONS = tuple(round(value / 10, 1) for value in range(1, 11))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate early-season crop classification on held-out frh03."
    )
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--test-region", default="frh03")
    parser.add_argument("--baseline-model", default=str(DEFAULT_RF_MODEL))
    parser.add_argument("--transformer-model", default=str(DEFAULT_TRANSFORMER_MODEL))
    parser.add_argument(
        "--lstm-model",
        default=None,
        help="Optional LSTM checkpoint to include in the comparison.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(
            PROJECT_ROOT
            / "results"
            / "sentinel-2-breizh-crops"
            / "00-initial-frh03"
            / "early-season-frh03"
        ),
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def prefix_masks(x_batch: torch.Tensor, fractions=DEFAULT_FRACTIONS):
    valid = valid_timestep_mask(x_batch)
    lengths = valid.sum(dim=1)
    if torch.any(lengths < 1):
        raise ValueError("Every parcel must contain at least one valid observation.")
    positions = torch.arange(x_batch.size(1), device=x_batch.device).view(1, 1, -1)
    fraction_tensor = torch.tensor(
        fractions, dtype=torch.float32, device=x_batch.device
    ).view(-1, 1)
    keep = torch.ceil(fraction_tensor * lengths.view(1, -1)).long().clamp(min=1)
    masks = positions < keep.unsqueeze(-1)
    return masks, keep


def baseline_prefix_features(x_batch, masks, keep):
    expanded = x_batch.unsqueeze(0) * masks.unsqueeze(-1)
    return expanded.sum(dim=2) / keep.unsqueeze(-1)


def predict_early_season(
    loader,
    baseline,
    sequence_models,
    device,
    fractions=DEFAULT_FRACTIONS,
    max_batches=None,
):
    labels, parcel_ids = [], []
    predictions = {"baseline": [[] for _ in fractions]}
    predictions.update(
        {model_name: [[] for _ in fractions] for model_name in sequence_models}
    )
    with torch.inference_mode():
        progress = tqdm(loader, desc="Early-season evaluation", unit="batch")
        for batch_index, (x_batch, y_batch, ids) in enumerate(progress):
            if max_batches is not None and batch_index >= max_batches:
                break
            labels.append(y_batch.numpy())
            parcel_ids.extend(ids)
            masks, keep = prefix_masks(x_batch, fractions)

            features = baseline_prefix_features(x_batch, masks, keep)
            flat_features = features.reshape(-1, features.size(-1)).numpy()
            baseline_batch = baseline.predict(flat_features).reshape(
                len(fractions), x_batch.size(0)
            )

            masks_device = masks.to(device)
            repeated_x = x_batch.to(device).unsqueeze(0).expand(
                len(fractions), -1, -1, -1
            )
            truncated_x = repeated_x * masks_device.unsqueeze(-1)
            flat_x = truncated_x.reshape(-1, x_batch.size(1), x_batch.size(2))
            sequence_batches = {}
            for model_name, model in sequence_models.items():
                model_x, model_mask = compatible_sequence_input(model, flat_x)
                model_batch = model(model_x, model_mask).argmax(dim=-1)
                sequence_batches[model_name] = model_batch.reshape(
                    len(fractions), x_batch.size(0)
                ).cpu().numpy()

            for fraction_index in range(len(fractions)):
                predictions["baseline"][fraction_index].append(
                    baseline_batch[fraction_index]
                )
                for model_name, model_batch in sequence_batches.items():
                    predictions[model_name][fraction_index].append(
                        model_batch[fraction_index]
                    )

    if not labels:
        raise ValueError("Early-season evaluation produced no batches.")
    y_true = np.concatenate(labels)
    combined = {
        model_name: [np.concatenate(parts) for parts in fraction_predictions]
        for model_name, fraction_predictions in predictions.items()
    }
    return y_true, combined, parcel_ids


def first_fraction_reaching(rows, metric, target_ratio):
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


def plot_metric(table, metric, output_path):
    figure, axis = plt.subplots(figsize=(9, 6))
    for model_name, group in table.groupby("model"):
        axis.plot(
            group["season_fraction"] * 100,
            group[metric] * 100,
            marker="o",
            label=model_name.replace("_", " ").title(),
        )
    axis.set(
        xlabel="Available observations (%)",
        ylabel=metric.replace("_", " ").title() + " (%)",
        title=f"Early-season {metric.replace('_', ' ')}",
    )
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def main():
    args = parse_args()
    device = resolve_device(args.device)
    print(f"Loading Random Forest from {args.baseline_model}")
    baseline, baseline_metadata = load_baseline(args.baseline_model)
    print(f"Loading Transformer from {args.transformer_model} on {device}")
    transformer, transformer_metadata, transformer_config = load_transformer(
        args.transformer_model, device
    )
    sequence_models = {"transformer": transformer}
    model_metadata = {
        "baseline": baseline_metadata,
        "transformer": {
            **transformer_metadata,
            "config": transformer_config,
        },
    }
    if args.lstm_model:
        print(f"Loading LSTM from {args.lstm_model} on {device}")
        lstm, lstm_metadata, lstm_config = load_sequence_model(
            args.lstm_model, device
        )
        if lstm_metadata.get("model_type") != "lstm":
            raise ValueError(f"Expected an LSTM checkpoint at {args.lstm_model}")
        sequence_models["lstm"] = lstm
        model_metadata["lstm"] = {**lstm_metadata, "config": lstm_config}
    loader = get_evaluation_dataloader(
        root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        region=args.test_region,
    )
    class_names = get_class_names(loader.dataset)
    y_true, predictions, parcel_ids = predict_early_season(
        loader,
        baseline,
        sequence_models,
        device,
        max_batches=args.max_batches,
    )
    if len(y_true) != len(parcel_ids):
        raise RuntimeError("Parcel IDs and labels became misaligned.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metric_rows, class_rows = [], []
    thresholds = {}
    for model_name, fraction_predictions in predictions.items():
        model_rows = []
        for fraction, y_pred in zip(DEFAULT_FRACTIONS, fraction_predictions):
            metrics, per_class, _ = calculate_metrics(y_true, y_pred, class_names)
            row = {
                "model": model_name,
                "season_fraction": fraction,
                **metrics,
            }
            model_rows.append(row)
            metric_rows.append(row)
            for record in per_class.to_dict(orient="records"):
                class_rows.append(
                    {"model": model_name, "season_fraction": fraction, **record}
                )
        thresholds[model_name] = {
            "macro_f1_80_percent": first_fraction_reaching(
                model_rows, "macro_f1", 0.8
            ),
            "macro_f1_90_percent": first_fraction_reaching(
                model_rows, "macro_f1", 0.9
            ),
            "accuracy_80_percent": first_fraction_reaching(
                model_rows, "accuracy", 0.8
            ),
            "accuracy_90_percent": first_fraction_reaching(
                model_rows, "accuracy", 0.9
            ),
        }

    metrics_table = pd.DataFrame(metric_rows)
    metrics_table.to_csv(output_dir / "metrics_by_fraction.csv", index=False)
    pd.DataFrame(class_rows).to_csv(
        output_dir / "per_class_f1_by_fraction.csv", index=False
    )
    plot_metric(metrics_table, "accuracy", output_dir / "accuracy_by_fraction.png")
    plot_metric(metrics_table, "macro_f1", output_dir / "macro_f1_by_fraction.png")
    plot_metric(metrics_table, "weighted_f1", output_dir / "weighted_f1_by_fraction.png")
    summary = {
        "evaluation": {
            "region": args.test_region,
            "held_out": True,
            "sample_count": int(len(y_true)),
            "fractions": list(DEFAULT_FRACTIONS),
            "max_batches": args.max_batches,
            "method": "retain the first ceil(fraction * valid_observations) observations",
            "class_names": class_names,
        },
        "model_metadata": model_metadata,
        "thresholds": thresholds,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(metrics_table.to_string(index=False))
    print(json.dumps(thresholds, indent=2))
    print(f"Saved early-season artifacts to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
