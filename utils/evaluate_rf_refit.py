"""Evaluate an existing paper-aligned Random Forest on one BreizhCrops region."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset_loader import benchmark_rf_transform, make_dataset  # noqa: E402
from models.rf_benchmark import feature_collate  # noqa: E402
from utils.evaluate import (  # noqa: E402
    get_class_names,
    load_baseline,
    save_model_results,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate the frozen 923-feature Random Forest without retraining."
    )
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--test-region", default="frh04")
    parser.add_argument(
        "--model",
        default=str(PROJECT_ROOT / "models" / "rf_published_final_refit.pkl"),
    )
    parser.add_argument(
        "--output-dir",
        default=str(
            PROJECT_ROOT
            / "results"
            / "sentinel-2-breizh-crops"
            / "03-final-refits"
            / "held-out-frh04"
        ),
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    print(f"Loading Random Forest from {args.model}")
    model, metadata = load_baseline(args.model)
    if getattr(model, "n_features_in_", None) != 923:
        raise ValueError("Expected the paper-aligned 923-feature Random Forest.")
    # Training stored verbose=1, which otherwise prints 300-tree joblib status
    # messages for every prediction batch.
    model.verbose = 0

    dataset = make_dataset(
        args.test_region,
        root=args.data_root,
        transform=benchmark_rf_transform,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=feature_collate,
    )
    labels, predictions, parcel_ids = [], [], []
    for batch_index, (x_batch, y_batch, ids) in enumerate(
        tqdm(loader, desc="Paper-aligned RF evaluation", unit="batch")
    ):
        if args.max_batches is not None and batch_index >= args.max_batches:
            break
        labels.append(y_batch.numpy())
        predictions.append(model.predict(x_batch.numpy()))
        parcel_ids.extend(ids)
    if not labels:
        raise ValueError("Evaluation produced no batches.")

    y_true = np.concatenate(labels)
    y_pred = np.concatenate(predictions)
    evaluation_metadata = {
        "region": args.test_region,
        "held_out": True,
        "class_names": get_class_names(dataset),
        "batch_size": args.batch_size,
        "max_batches": args.max_batches,
        "sample_count": int(len(y_true)),
    }
    metrics = save_model_results(
        args.output_dir,
        "random-forest",
        y_true,
        y_pred,
        parcel_ids,
        evaluation_metadata["class_names"],
        metadata,
        evaluation_metadata,
    )
    print(json.dumps(metrics, indent=2))
    print(f"Saved RF evaluation artifacts to {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
