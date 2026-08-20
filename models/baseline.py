"""Train the Random Forest temporal-feature baseline."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.dataset_loader import (  # noqa: E402
    NUM_BANDS,
    get_regional_dataloaders,
    get_numpy_data_from_loader,
)


def train_model_grid_search(X_train, y_train):
    parameters = {
        "n_estimators": [200, 400],
        "max_depth": [20, None],
        "min_samples_leaf": [1, 2],
    }
    estimator = RandomForestClassifier(
        class_weight="balanced_subsample", random_state=42, n_jobs=-1
    )
    search = GridSearchCV(
        estimator,
        parameters,
        scoring="f1_macro",
        cv=3,
        n_jobs=-1,
        verbose=2,
        refit=True,
    )
    search.fit(X_train, y_train)
    print("Best parameters:", search.best_params_)
    print(f"Best cross-validation macro F1: {search.best_score_:.4f}")
    return search.best_estimator_, search.best_params_, search.best_score_


def train_model_fixed(X_train, y_train):
    """Fit the hyperparameters selected during the preliminary RF search."""
    parameters = {
        "n_estimators": 400,
        "max_depth": 20,
        "min_samples_leaf": 2,
    }
    estimator = RandomForestClassifier(
        **parameters,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )
    estimator.fit(X_train, y_train)
    return estimator, parameters


def save_model(model, metadata, filepath):
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with filepath.open("wb") as handle:
        pickle.dump({"model": model, "metadata": metadata}, handle)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--output", default="models/rf_baseline.pkl")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--train-regions", nargs="+", default=["frh01", "frh02"]
    )
    parser.add_argument("--val-region", default="frh03")
    parser.add_argument(
        "--fixed-parameters",
        action="store_true",
        help="Reuse the preliminary best RF parameters instead of a new grid search.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    train_loader, val_loader = get_regional_dataloaders(
        train_regions=args.train_regions,
        val_region=args.val_region,
        root=args.data_root,
        batch_size=args.batch_size,
    )
    X_train, y_train, _ = get_numpy_data_from_loader(train_loader)
    X_val, y_val, _ = get_numpy_data_from_loader(val_loader)

    print(f"Training parcels: {len(y_train):,}; validation parcels: {len(y_val):,}")
    if args.fixed_parameters:
        model, best_parameters = train_model_fixed(X_train, y_train)
        cv_macro_f1 = None
    else:
        model, best_parameters, cv_macro_f1 = train_model_grid_search(
            X_train, y_train
        )
    predictions = model.predict(X_val)
    val_accuracy = accuracy_score(y_val, predictions)
    val_macro_f1 = f1_score(y_val, predictions, average="macro")
    metadata = {
        "model_type": "random_forest",
        "feature_type": "padding_aware_temporal_band_means",
        "num_bands": NUM_BANDS,
        "train_regions": args.train_regions,
        "validation_region": args.val_region,
        "best_parameters": best_parameters,
        "cv_macro_f1": cv_macro_f1,
        "parameter_selection": (
            "preliminary_search" if args.fixed_parameters else "current_grid_search"
        ),
        "validation_accuracy": val_accuracy,
        "validation_macro_f1": val_macro_f1,
        "random_seed": 42,
    }
    save_model(model, metadata, args.output)
    Path(args.output).with_suffix(".json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Validation accuracy: {val_accuracy:.4f}")
    print(f"Validation macro F1: {val_macro_f1:.4f}")
    print(f"Saved model to {args.output}")


if __name__ == "__main__":
    main()
