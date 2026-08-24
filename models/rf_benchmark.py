"""Train the paper-aligned BreizhCrops Random Forest development model."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset_loader import (  # noqa: E402
    BENCHMARK_RF_GRID_FREQUENCY_DAYS,
    BENCHMARK_RF_GRID_SIZE,
    BENCHMARK_RF_GRID_START,
    NUM_BANDS,
    benchmark_rf_transform,
    make_multi_region_dataset,
)


def benchmark_rf_parameters() -> dict:
    """Return the fixed parameters reported by the BreizhCrops paper."""
    return {
        "n_estimators": 500,
        "max_depth": 25,
        "max_features": "sqrt",
        "criterion": "gini",
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "bootstrap": True,
        "class_weight": None,
        "random_state": 42,
        "n_jobs": -1,
    }


def feature_collate(batch):
    features, labels, parcel_ids = zip(*batch)
    return (
        torch.stack([torch.as_tensor(item, dtype=torch.float32) for item in features]),
        torch.as_tensor(labels, dtype=torch.long),
        list(parcel_ids),
    )


def load_features(dataset, batch_size: int, description: str):
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=feature_collate,
    )
    features = None
    labels = np.empty(len(dataset), dtype=np.int64)
    parcel_ids = [None] * len(dataset)
    offset = 0
    for x_batch, y_batch, ids in tqdm(loader, desc=description, unit="batch"):
        x_numpy = x_batch.numpy()
        if features is None:
            features = np.empty(
                (len(dataset), x_numpy.shape[1]), dtype=x_numpy.dtype
            )
        end = offset + len(y_batch)
        features[offset:end] = x_numpy
        labels[offset:end] = y_batch.numpy()
        parcel_ids[offset:end] = ids
        offset = end
    if features is None:
        raise ValueError("Cannot train Random Forest on an empty dataset.")
    return features, labels, parcel_ids


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the paper-aligned Random Forest and evaluate one region."
    )
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "data"))
    parser.add_argument(
        "--train-regions", nargs="+", default=["frh01", "frh02"]
    )
    parser.add_argument("--val-region", default="frh03")
    parser.add_argument(
        "--final-refit", action="store_true",
        help="Label H01+H02+H03 training and H04 evaluation as the frozen final run.",
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=None,
        help="Override the published 500-tree preset for a faster experiment.",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "models" / "rf_benchmark_development.pkl"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output = Path(args.output)
    latest_artifacts = {
        output,
        output.with_suffix(".json"),
    }
    existing = [str(path) for path in latest_artifacts if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite an existing benchmark artifact: "
            + ", ".join(existing)
        )

    train_dataset = make_multi_region_dataset(
        args.train_regions,
        root=args.data_root,
        transform=benchmark_rf_transform,
    )
    val_dataset = make_multi_region_dataset(
        [args.val_region],
        root=args.data_root,
        transform=benchmark_rf_transform,
    )
    X_train, y_train, _ = load_features(
        train_dataset, args.batch_size, "Preparing benchmark train features"
    )
    parameters = benchmark_rf_parameters()
    if args.n_estimators is not None:
        if args.n_estimators < 1:
            raise ValueError("--n-estimators must be at least 1.")
        parameters["n_estimators"] = args.n_estimators
    elif args.final_refit:
        # Keep the published preset available while making the large Colab
        # H01+H02+H03 final run practical on its two CPU workers.
        parameters["n_estimators"] = 300
    model = RandomForestClassifier(**parameters, verbose=1)
    print(
        f"Training benchmark RF on {len(y_train):,} parcels with "
        f"{X_train.shape[1]:,} features"
    )
    model.fit(X_train, y_train)
    # Keep H04/H03 features out of memory while the forest is being fitted.
    X_val, y_val, _ = load_features(
        val_dataset, args.batch_size, "Preparing benchmark validation features"
    )
    predictions = model.predict(X_val)

    metadata = {
        "model_type": "random_forest",
        "experiment": (
            "breizhcrops_paper_aligned_final_refit"
            if args.final_refit else "breizhcrops_paper_aligned_development"
        ),
        "feature_type": "cloud_free_linear_interpolation_5_day_71x13_flattened",
        "feature_count": int(X_train.shape[1]),
        "num_bands": NUM_BANDS,
        "grid_start": BENCHMARK_RF_GRID_START,
        "grid_size": BENCHMARK_RF_GRID_SIZE,
        "grid_frequency_days": BENCHMARK_RF_GRID_FREQUENCY_DAYS,
        "grid_endpoint_note": (
            "The paper specifies 71 five-day dates but not their endpoints; "
            "this implementation uses the interior full-year grid."
        ),
        "cloud_rule": "QA60 equals zero",
        "train_regions": list(args.train_regions),
        "validation_region": None if args.final_refit else args.val_region,
        "test_region": args.val_region if args.final_refit else None,
        "held_out_evaluation": bool(args.final_refit),
        "parameters": parameters,
        ("test_accuracy" if args.final_refit else "validation_accuracy"): accuracy_score(y_val, predictions),
        ("test_balanced_accuracy" if args.final_refit else "validation_balanced_accuracy"): balanced_accuracy_score(y_val, predictions),
        ("test_macro_f1" if args.final_refit else "validation_macro_f1"): f1_score(y_val, predictions, average="macro"),
        ("test_weighted_f1" if args.final_refit else "validation_weighted_f1"): f1_score(y_val, predictions, average="weighted"),
        "reference": "Russwurm et al., BreizhCrops, ISPRS Archives 2020",
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        pickle.dump({"model": model, "metadata": metadata}, handle)
    output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))
    print(f"Saved benchmark development RF to {output}")


if __name__ == "__main__":
    main()
