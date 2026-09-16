"""Unified held-out evaluation for the Random Forest and Transformer.

Both models are evaluated in one deterministic pass over the same BreizhCrops
parcels. This keeps labels and parcel IDs aligned and produces reusable metrics,
tables, predictions, and confusion-matrix figures for the project report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEEP_LEARNING_ROOT = PROJECT_ROOT / "models" / "deep-learning"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(DEEP_LEARNING_ROOT))

from data.dataset_loader import (  # noqa: E402
    REGIONS,
    get_evaluation_dataloader,
    temporal_mean_features,
    valid_timestep_mask,
)
from model import CropClassifier, LSTMClassifier  # noqa: E402


DEFAULT_RF_MODEL = PROJECT_ROOT / "models" / "rf_baseline.pkl"
DEFAULT_TRANSFORMER_MODEL = DEEP_LEARNING_ROOT / "checkpoints" / "model_best.pt"
DEFAULT_LSTM_MODEL = DEEP_LEARNING_ROOT / "checkpoints" / "lstm_best.pt"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate trained crop classifiers on a selected region."
    )
    parser.add_argument(
        "--model",
        choices=("baseline", "transformer", "lstm", "both", "all"),
        default="both",
    )
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--test-region", default=REGIONS["test"])
    parser.add_argument("--baseline-model", default=str(DEFAULT_RF_MODEL))
    parser.add_argument("--transformer-model", default=str(DEFAULT_TRANSFORMER_MODEL))
    parser.add_argument("--lstm-model", default=str(DEFAULT_LSTM_MODEL))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "results"))
    parser.add_argument(
        "--dump-probs",
        default=None,
        metavar="PATH",
        help="Write probabilities for one neural model to an NPZ for fusion.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Limit evaluation batches for smoke tests; omit for the final run.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(requested)


def load_baseline(path: str | Path):
    with Path(path).open("rb") as handle:
        artifact = pickle.load(handle)
    if isinstance(artifact, dict) and "model" in artifact:
        return artifact["model"], artifact.get("metadata", {})
    return artifact, {}


def load_sequence_model(path: str | Path, device: torch.device):
    checkpoint = torch.load(path, map_location=device)
    required = {"model_state", "config"}
    missing = required.difference(checkpoint)
    if missing:
        raise ValueError(f"Transformer checkpoint is missing: {sorted(missing)}")
    metadata = checkpoint.get("metadata", {})
    model_type = metadata.get("model_type", "transformer")
    model_classes = {"transformer": CropClassifier, "lstm": LSTMClassifier}
    if model_type not in model_classes:
        raise ValueError(f"Unsupported sequence model type: {model_type}")
    model = model_classes[model_type](**checkpoint["config"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, metadata, checkpoint["config"]


def load_transformer(path: str | Path, device: torch.device):
    """Backward-compatible loader used by the early-season evaluator."""
    model, metadata, config = load_sequence_model(path, device)
    if metadata.get("model_type", "transformer") != "transformer":
        raise ValueError(f"Expected a Transformer checkpoint at {path}")
    return model, metadata, config


def get_class_names(dataset) -> list[str]:
    mapping = (
        dataset.index[["classid", "classname"]]
        .drop_duplicates()
        .sort_values("classid")
    )
    expected = list(range(dataset.nclasses))
    actual = mapping["classid"].astype(int).tolist()
    if actual != expected:
        raise ValueError(f"Unexpected class IDs: {actual}; expected {expected}")
    return mapping["classname"].astype(str).tolist()


def compatible_sequence_input(model, x_batch):
    """Respect a frozen model's learned positional-table length at inference."""
    model_x = x_batch
    positional = getattr(model, "pos_enc", None)
    table = getattr(positional, "position_embedding_table", None)
    if table is not None and model_x.size(1) > table.num_embeddings:
        model_x = model_x[:, : table.num_embeddings]
    return model_x, valid_timestep_mask(model_x).float()


def predict_all(
    loader, baseline, sequence_models, device, max_batches=None, keep_probs=False
):
    labels, parcel_ids = [], []
    predictions = {}
    probabilities = {}
    if baseline is not None:
        predictions["baseline"] = []
    for model_name in sequence_models:
        predictions[model_name] = []
        if keep_probs:
            probabilities[model_name] = []

    with torch.inference_mode():
        progress = tqdm(loader, desc="Held-out evaluation", unit="batch")
        for batch_index, (x_batch, y_batch, ids) in enumerate(progress):
            if max_batches is not None and batch_index >= max_batches:
                break
            labels.append(y_batch.numpy())
            parcel_ids.extend(ids)
            if baseline is not None:
                features = temporal_mean_features(x_batch).numpy()
                predictions["baseline"].append(baseline.predict(features))
            if sequence_models:
                x_device = x_batch.to(device)
                for model_name, model in sequence_models.items():
                    model_x, model_mask = compatible_sequence_input(model, x_device)
                    logits = model(model_x, model_mask)
                    predictions[model_name].append(
                        logits.argmax(dim=-1).cpu().numpy()
                    )
                    if keep_probs:
                        probabilities[model_name].append(
                            torch.softmax(logits.float(), dim=-1).cpu().numpy()
                        )

    if not labels:
        raise ValueError("Evaluation produced no batches.")
    y_true = np.concatenate(labels)
    stacked_predictions = {
        name: np.concatenate(parts) for name, parts in predictions.items()
    }
    stacked_probabilities = {
        name: np.concatenate(parts) for name, parts in probabilities.items()
    }
    return y_true, stacked_predictions, parcel_ids, stacked_probabilities


def confusion_pairs(matrix: np.ndarray, class_names: list[str], limit: int = 10):
    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(
        matrix,
        row_totals,
        out=np.zeros_like(matrix, dtype=float),
        where=row_totals != 0,
    )
    candidates = []
    for true_id in range(len(class_names)):
        for predicted_id in range(len(class_names)):
            if true_id == predicted_id:
                continue
            candidates.append(
                {
                    "true_class": class_names[true_id],
                    "predicted_class": class_names[predicted_id],
                    "count": int(matrix[true_id, predicted_id]),
                    "fraction_of_true_class": float(normalized[true_id, predicted_id]),
                }
            )
    return sorted(
        candidates,
        key=lambda item: (item["fraction_of_true_class"], item["count"]),
        reverse=True,
    )[:limit]


def calculate_metrics(y_true, y_pred, class_names):
    class_ids = np.arange(len(class_names))
    macro = precision_recall_fscore_support(
        y_true, y_pred, labels=class_ids, average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        y_true, y_pred, labels=class_ids, average="weighted", zero_division=0
    )
    per_class = precision_recall_fscore_support(
        y_true, y_pred, labels=class_ids, average=None, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=class_ids)
    metrics = {
        "sample_count": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
    }
    per_class_table = pd.DataFrame(
        {
            "class_id": class_ids,
            "class_name": class_names,
            "precision": per_class[0],
            "recall": per_class[1],
            "f1": per_class[2],
            "support": per_class[3].astype(int),
        }
    )
    return metrics, per_class_table, matrix


def save_confusion_plot(matrix, class_names, path, normalized=False):
    values = matrix
    number_format = "d"
    title = "Confusion matrix"
    if normalized:
        row_totals = matrix.sum(axis=1, keepdims=True)
        values = np.divide(
            matrix,
            row_totals,
            out=np.zeros_like(matrix, dtype=float),
            where=row_totals != 0,
        )
        number_format = ".2f"
        title = "Row-normalized confusion matrix"
    figure, axis = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        values,
        annot=True,
        fmt=number_format,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axis,
    )
    axis.set(title=title, xlabel="Predicted class", ylabel="True class")
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def save_model_results(
    output_root,
    model_name,
    y_true,
    y_pred,
    parcel_ids,
    class_names,
    model_metadata,
    evaluation_metadata,
):
    output_dir = Path(output_root) / model_name
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics, per_class, matrix = calculate_metrics(y_true, y_pred, class_names)
    payload = {
        "model": model_name,
        "evaluation": evaluation_metadata,
        "model_metadata": model_metadata,
        "metrics": metrics,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    per_class.to_csv(output_dir / "per_class_metrics.csv", index=False)
    pd.DataFrame(matrix, index=class_names, columns=class_names).to_csv(
        output_dir / "confusion_matrix.csv"
    )
    np.save(output_dir / "confusion_matrix.npy", matrix)
    (output_dir / "confusion_pairs.json").write_text(
        json.dumps(confusion_pairs(matrix, class_names), indent=2), encoding="utf-8"
    )
    pd.DataFrame(
        {
            "parcel_id": parcel_ids,
            "true_class_id": y_true,
            "true_class_name": [class_names[index] for index in y_true],
            "predicted_class_id": y_pred,
            "predicted_class_name": [class_names[index] for index in y_pred],
            "correct": y_true == y_pred,
        }
    ).to_csv(output_dir / "predictions.csv", index=False)
    save_confusion_plot(
        matrix, class_names, output_dir / "confusion_matrix.png", normalized=False
    )
    save_confusion_plot(
        matrix,
        class_names,
        output_dir / "normalized_confusion_matrix.png",
        normalized=True,
    )
    return metrics


def main():
    args = parse_args()
    device = resolve_device(args.device)
    use_baseline = args.model in ("baseline", "both", "all")
    use_transformer = args.model in ("transformer", "both", "all")
    use_lstm = args.model in ("lstm", "all")
    baseline = None
    sequence_models = {}
    model_metadata = {}

    if use_baseline:
        print(f"Loading Random Forest from {args.baseline_model}")
        baseline, model_metadata["baseline"] = load_baseline(args.baseline_model)
    if use_transformer:
        print(f"Loading Transformer from {args.transformer_model} on {device}")
        transformer, metadata, config = load_transformer(
            args.transformer_model, device
        )
        sequence_models["transformer"] = transformer
        model_metadata["transformer"] = {**metadata, "config": config}
    if use_lstm:
        print(f"Loading LSTM from {args.lstm_model} on {device}")
        lstm, metadata, config = load_sequence_model(args.lstm_model, device)
        if metadata.get("model_type") != "lstm":
            raise ValueError(f"Expected an LSTM checkpoint at {args.lstm_model}")
        sequence_models["lstm"] = lstm
        model_metadata["lstm"] = {**metadata, "config": config}

    if args.dump_probs and (baseline is not None or len(sequence_models) != 1):
        raise ValueError("--dump-probs requires exactly one neural --model")

    loader = get_evaluation_dataloader(
        root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        region=args.test_region,
    )
    class_names = get_class_names(loader.dataset)
    y_true, predictions, parcel_ids, probabilities = predict_all(
        loader, baseline, sequence_models, device, args.max_batches,
        keep_probs=args.dump_probs is not None,
    )
    if len(parcel_ids) != len(y_true):
        raise RuntimeError("Parcel IDs and labels became misaligned.")

    evaluation_metadata = {
        "region": args.test_region,
        "held_out": args.test_region == REGIONS["test"] and args.max_batches is None,
        "class_names": class_names,
        "batch_size": args.batch_size,
        "max_batches": args.max_batches,
        "sample_count": int(len(y_true)),
    }
    summary = {}
    for model_name, y_pred in predictions.items():
        summary[model_name] = save_model_results(
            args.output_dir,
            model_name,
            y_true,
            y_pred,
            parcel_ids,
            class_names,
            model_metadata[model_name],
            evaluation_metadata,
        )
        print(model_name, json.dumps(summary[model_name], indent=2))

    if args.dump_probs:
        model_name = next(iter(sequence_models))
        checkpoint_path = (
            Path(args.lstm_model) if model_name == "lstm" else Path(args.transformer_model)
        )
        dump_path = Path(args.dump_probs)
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            dump_path,
            ids=np.asarray(parcel_ids, dtype=np.int64),
            y_true=y_true,
            probs=probabilities[model_name].astype(np.float32),
            class_names=np.asarray(class_names),
            region=np.asarray(args.test_region),
            modality=np.asarray("s2"),
            checkpoint_sha256=np.asarray(
                hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
            ),
        )
        print(f"Wrote probabilities to {dump_path}")

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.output_dir) / "comparison_summary.json").write_text(
        json.dumps(
            {"evaluation": evaluation_metadata, "models": summary}, indent=2
        ),
        encoding="utf-8",
    )
    print(f"Saved evaluation artifacts to {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
