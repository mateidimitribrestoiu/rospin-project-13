"""Evaluate frozen S1/S2 fusion methods with partial-season observations.

For every parcel and sensor, the evaluator exposes only the earliest
``ceil(fraction * observation_count)`` chronological acquisitions.  Neither
base model is retrained.  The scalar alphas and logistic-stacking coefficients
are loaded from their H03-selected full-season artifacts and applied unchanged
at every H04 fraction.
"""

from __future__ import annotations

import argparse
import hashlib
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
DEEP_LEARNING_ROOT = PROJECT_ROOT / "models" / "deep-learning"
sys.path.insert(0, str(DEEP_LEARNING_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset_loader import NUM_BANDS, make_dataset  # noqa: E402
from data.s1_loader import get_evaluation_dataloader_s1  # noqa: E402
from stretch_goal.stack_s1_s2 import stacking_features  # noqa: E402
from utils.early_season_refits import (  # noqa: E402
    DEFAULT_FRACTIONS,
    first_fraction_reaching,
    raw_collate,
    raw_l1c_transform,
    validate_fractions,
)
from utils.evaluate import (  # noqa: E402
    calculate_metrics,
    compatible_sequence_input,
    get_class_names,
    load_sequence_model,
    resolve_device,
)
from utils.evaluate_fusion import load_model  # noqa: E402


MODEL_LABELS = {
    "sentinel_2_lstm": "Sentinel-2 LSTM",
    "sentinel_1": "Sentinel-1",
    "fusion_macro_alpha": "Fusion - macro-F1 alpha",
    "fusion_accuracy_alpha": "Fusion - accuracy alpha",
    "fusion_logistic_stacker": "Fusion - logistic stacker",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s2-model", required=True)
    parser.add_argument("--s1-model", required=True)
    parser.add_argument("--s2-data-root", required=True)
    parser.add_argument("--s1-data-root", required=True)
    parser.add_argument("--macro-alpha-config", required=True)
    parser.add_argument("--accuracy-alpha-config", required=True)
    parser.add_argument("--stacker-config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--test-region", default="frh04")
    parser.add_argument("--fractions", nargs="+", type=float,
                        default=DEFAULT_FRACTIONS)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"),
                        default="auto")
    return parser.parse_args()


def checkpoint_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def s2_prefix_batch(raw_sequences, fraction: float) -> torch.Tensor:
    """Pad chronological Sentinel-2 prefixes without inspecting later values."""
    sequences = []
    for raw in raw_sequences:
        array = np.asarray(raw)
        keep = max(1, math.ceil(fraction * len(array)))
        reflectance = (
            array[:keep, :NUM_BANDS].astype(np.float32, copy=False) * 1e-4
        )
        sequences.append(torch.from_numpy(reflectance))
    return pad_sequence(sequences, batch_first=True, padding_value=0.0)


def padded_prefix_batch(
    x_batch: torch.Tensor, doy_batch: torch.Tensor, fraction: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Truncate a padded chronological batch independently for every row."""
    if x_batch.ndim != 3 or doy_batch.shape != x_batch.shape[:2]:
        raise ValueError("Expected x [B,T,C] and matching doy [B,T].")
    lengths = doy_batch.ne(0).sum(dim=1)
    if (lengths < 1).any():
        raise ValueError("Every sequence must contain at least one observation.")
    keep = torch.ceil(lengths.float() * float(fraction)).long().clamp(min=1)
    maximum = int(keep.max().item())
    positions = torch.arange(maximum, device=doy_batch.device).unsqueeze(0)
    mask = positions < keep.unsqueeze(1)
    x_prefix = x_batch[:, :maximum] * mask.unsqueeze(-1).to(x_batch.dtype)
    doy_prefix = doy_batch[:, :maximum] * mask.to(doy_batch.dtype)
    return x_prefix, doy_prefix, mask.to(x_batch.dtype)


def predict_s2(model, args, fractions, device):
    dataset = make_dataset(
        args.test_region, args.s2_data_root, transform=raw_l1c_transform
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=raw_collate,
    )
    labels, parcel_ids = [], []
    probabilities = [[] for _ in fractions]
    with torch.inference_mode():
        progress = tqdm(loader, desc="Early-season Sentinel-2", unit="batch")
        for batch_index, (raw_sequences, y_batch, ids) in enumerate(progress):
            if args.max_batches is not None and batch_index >= args.max_batches:
                break
            labels.append(y_batch.numpy())
            parcel_ids.extend(ids)
            for fraction_index, fraction in enumerate(fractions):
                x_batch = s2_prefix_batch(raw_sequences, fraction).to(device)
                model_x, model_mask = compatible_sequence_input(model, x_batch)
                logits = model(model_x, model_mask)
                probabilities[fraction_index].append(
                    torch.softmax(logits.float(), dim=-1).cpu().numpy()
                )
    if not labels:
        raise ValueError("Sentinel-2 loader produced no batches.")
    return (
        np.asarray(parcel_ids, dtype=np.int64), np.concatenate(labels),
        [np.concatenate(parts) for parts in probabilities],
        get_class_names(dataset),
    )


def predict_s1(model, args, fractions, device):
    loader = get_evaluation_dataloader_s1(
        args.s1_data_root, args.test_region, args.batch_size, args.num_workers
    )
    labels, parcel_ids = [], []
    probabilities = [[] for _ in fractions]
    with torch.inference_mode():
        progress = tqdm(loader, desc="Early-season Sentinel-1", unit="batch")
        for batch_index, (x_batch, doy_batch, y_batch, ids) in enumerate(progress):
            if args.max_batches is not None and batch_index >= args.max_batches:
                break
            labels.append(y_batch.numpy())
            parcel_ids.extend(ids)
            x_batch, doy_batch = x_batch.to(device), doy_batch.to(device)
            for fraction_index, fraction in enumerate(fractions):
                x_prefix, doy_prefix, mask = padded_prefix_batch(
                    x_batch, doy_batch, fraction
                )
                logits = model(x_prefix, doy_prefix, mask)
                probabilities[fraction_index].append(
                    torch.softmax(logits.float(), dim=-1).cpu().numpy()
                )
    if not labels:
        raise ValueError("Sentinel-1 loader produced no batches.")
    return (
        np.asarray(parcel_ids, dtype=np.int64), np.concatenate(labels),
        [np.concatenate(parts) for parts in probabilities],
        get_class_names(loader.dataset),
    )


def align_modalities(s2_result, s1_result):
    s2_ids, s2_y, s2_probs, s2_classes = s2_result
    s1_ids, s1_y, s1_probs, s1_classes = s1_result
    if s2_classes != s1_classes:
        raise ValueError("Sentinel-1 and Sentinel-2 class orders disagree.")
    if len(np.unique(s2_ids)) != len(s2_ids) or len(np.unique(s1_ids)) != len(s1_ids):
        raise ValueError("A modality contains duplicate parcel IDs.")
    common = np.intersect1d(s2_ids, s1_ids)
    if len(common) != len(s2_ids) or len(common) != len(s1_ids):
        raise ValueError(
            f"Incomplete sensor coverage: S2={len(s2_ids):,}, "
            f"S1={len(s1_ids):,}, common={len(common):,}."
        )

    def positions(ids):
        order = np.argsort(ids)
        return order[np.searchsorted(ids[order], common)]

    s2_order, s1_order = positions(s2_ids), positions(s1_ids)
    if not np.array_equal(s2_y[s2_order], s1_y[s1_order]):
        raise ValueError("Labels disagree after parcel-ID alignment.")
    return (
        common, s2_y[s2_order],
        [probs[s2_order] for probs in s2_probs],
        [probs[s1_order] for probs in s1_probs], s2_classes,
    )


def load_alpha(path: str | Path) -> float:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    alpha = float(payload["chosen_alpha"])
    if not 0 <= alpha <= 1:
        raise ValueError(f"Invalid frozen alpha {alpha} in {path}.")
    return alpha


def stacker_probabilities(p_s2, p_s1, configuration):
    features = stacking_features(p_s2, p_s1)
    mean = np.asarray(configuration["scaler_mean"], dtype=np.float64)
    scale = np.asarray(configuration["scaler_scale"], dtype=np.float64)
    coefficients = np.asarray(configuration["coefficients"], dtype=np.float64)
    intercept = np.asarray(configuration["intercept"], dtype=np.float64)
    classes = np.asarray(configuration["classes"], dtype=np.int64)
    if features.shape[1] != len(mean) or mean.shape != scale.shape:
        raise ValueError("Stacker scaler dimensions do not match fusion features.")
    standardized = (features - mean) / scale
    scores = standardized @ coefficients.T + intercept
    scores -= scores.max(axis=1, keepdims=True)
    probabilities = np.exp(scores)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities, classes


def plot_metric(table: pd.DataFrame, metric: str, output_path: Path):
    figure, axis = plt.subplots(figsize=(12, 7))
    colors = {
        "sentinel_2_lstm": "#0072B2", "sentinel_1": "#E69F00",
        "fusion_macro_alpha": "#009E73", "fusion_accuracy_alpha": "#CC79A7",
        "fusion_logistic_stacker": "#D55E00",
    }
    for model_name, group in table.groupby("model", sort=False):
        group = group.sort_values("season_fraction")
        is_fusion = model_name.startswith("fusion_")
        axis.plot(
            group["season_fraction"] * 100, group[metric] * 100,
            marker="o", linewidth=3 if is_fusion else 2,
            linestyle="-" if is_fusion else "--", color=colors[model_name],
            label=MODEL_LABELS[model_name],
        )
    axis.set(
        xlabel="Available chronological observations per sensor (%)",
        ylabel=metric.replace("_", " ").title() + " (%)",
        title=f"Frozen S1/S2 early-season {metric.replace('_', ' ')} on FRH04",
    )
    axis.set_xticks(np.arange(10, 101, 10))
    axis.grid(alpha=0.25)
    axis.legend(ncol=2, fontsize=9)
    figure.tight_layout()
    figure.savefig(output_path, dpi=240, bbox_inches="tight")
    plt.close(figure)


def main():
    args = parse_args()
    fractions = validate_fractions(args.fractions)
    device = resolve_device(args.device)
    print(f"Loading frozen Sentinel-2 LSTM from {args.s2_model} on {device}")
    s2_model, s2_metadata, _ = load_sequence_model(args.s2_model, device)
    if s2_metadata.get("model_type") != "lstm":
        raise ValueError("--s2-model must be the final LSTM checkpoint.")
    print(f"Loading frozen Sentinel-1 model from {args.s1_model} on {device}")
    s1_model, s1_metadata, _ = load_model(args.s1_model, "temporal", device)

    s2_result = predict_s2(s2_model, args, fractions, device)
    s1_result = predict_s1(s1_model, args, fractions, device)
    parcel_ids, y_true, s2_parts, s1_parts, class_names = align_modalities(
        s2_result, s1_result
    )
    print(f"Aligned {len(parcel_ids):,} parcels with complete S1/S2 coverage.")

    macro_alpha = load_alpha(args.macro_alpha_config)
    accuracy_alpha = load_alpha(args.accuracy_alpha_config)
    stacker_config = json.loads(Path(args.stacker_config).read_text(encoding="utf-8"))
    metric_rows, class_rows = [], []
    model_rows = {name: [] for name in MODEL_LABELS}
    for fraction, p_s2, p_s1 in zip(fractions, s2_parts, s1_parts):
        stack_probs, stack_classes = stacker_probabilities(
            p_s2, p_s1, stacker_config
        )
        probability_sets = {
            "sentinel_2_lstm": (p_s2, np.arange(len(class_names))),
            "sentinel_1": (p_s1, np.arange(len(class_names))),
            "fusion_macro_alpha": (
                macro_alpha * p_s2 + (1 - macro_alpha) * p_s1,
                np.arange(len(class_names)),
            ),
            "fusion_accuracy_alpha": (
                accuracy_alpha * p_s2 + (1 - accuracy_alpha) * p_s1,
                np.arange(len(class_names)),
            ),
            "fusion_logistic_stacker": (stack_probs, stack_classes),
        }
        for model_name, (probabilities, classes) in probability_sets.items():
            y_pred = classes[probabilities.argmax(axis=1)]
            metrics, per_class, _ = calculate_metrics(
                y_true, y_pred, class_names
            )
            row = {
                "model": model_name, "model_label": MODEL_LABELS[model_name],
                "season_fraction": fraction, **metrics,
            }
            metric_rows.append(row)
            model_rows[model_name].append(row)
            for record in per_class.to_dict(orient="records"):
                class_rows.append({
                    "model": model_name,
                    "model_label": MODEL_LABELS[model_name],
                    "season_fraction": fraction, **record,
                })
        print(
            f"Fraction {fraction:.0%}: "
            + ", ".join(
                f"{MODEL_LABELS[name]}={model_rows[name][-1]['accuracy']:.2%}"
                for name in MODEL_LABELS
            ),
            flush=True,
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_table = pd.DataFrame(metric_rows)
    class_table = pd.DataFrame(class_rows)
    metrics_table.to_csv(output_dir / "metrics_by_fraction.csv", index=False)
    class_table.to_csv(
        output_dir / "per_class_metrics_by_fraction.csv", index=False
    )
    for metric in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"):
        plot_metric(metrics_table, metric, output_dir / f"{metric}_by_fraction.png")

    thresholds = {
        model_name: {
            f"{metric}_{int(ratio * 100)}_percent": first_fraction_reaching(
                rows, metric, ratio
            )
            for metric in ("accuracy", "macro_f1", "weighted_f1")
            for ratio in (0.8, 0.9, 0.95)
        }
        for model_name, rows in model_rows.items()
    }
    summary = {
        "evaluation": {
            "region": args.test_region,
            "held_out": args.test_region == "frh04" and args.max_batches is None,
            "protocol": "post_hoc_early_season_on_frozen_final_models",
            "confirmatory": False,
            "sample_count": int(len(y_true)),
            "fractions": list(fractions),
            "method": "first ceil(fraction * observations) independently per sensor",
            "chronological": True,
            "retraining": False,
            "h04_selection": False,
            "class_names": class_names,
        },
        "frozen_fusion": {
            "macro_f1_alpha": macro_alpha,
            "accuracy_alpha": accuracy_alpha,
            "stacker_development_region": stacker_config.get("development_region"),
            "stacker_selected_C": stacker_config.get("chosen", {}).get("C"),
            "stacker_selection_metric": stacker_config.get("selection_metric"),
        },
        "checkpoint_sha256": {
            "sentinel_2_lstm": checkpoint_hash(args.s2_model),
            "sentinel_1": checkpoint_hash(args.s1_model),
        },
        "thresholds": thresholds,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(metrics_table.to_string(index=False))
    print("Saved frozen fusion early-season artifacts to", output_dir)


if __name__ == "__main__":
    main()
