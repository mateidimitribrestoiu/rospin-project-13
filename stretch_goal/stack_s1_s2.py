"""Learn a leakage-safe S1/S2 stacking classifier on development predictions.

The base models are trained on H01+H02 and predict H03. A stratified H03 split
selects regularization for a multinomial logistic combiner; the selected
combiner is then refit on all H03 predictions and applied unchanged to H04
probabilities from the final H01+H02+H03 base models.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "models" / "deep-learning"))
sys.path.insert(0, str(PROJECT_ROOT))

from stretch_goal.blend_s1_s2 import load_pair  # noqa: E402
from utils.evaluate import save_model_results  # noqa: E402


def stacking_features(p_s2: np.ndarray, p_s1: np.ndarray) -> np.ndarray:
    """Centered log-probabilities preserve evidence while removing offsets."""
    log_s2 = np.log(np.clip(p_s2, 1e-7, 1.0))
    log_s1 = np.log(np.clip(p_s1, 1e-7, 1.0))
    log_s2 -= log_s2.mean(axis=1, keepdims=True)
    log_s1 -= log_s1.mean(axis=1, keepdims=True)
    return np.concatenate([log_s2, log_s1], axis=1)


def score(y_true: np.ndarray, y_pred: np.ndarray, metric: str) -> float:
    if metric == "accuracy":
        return float(accuracy_score(y_true, y_pred))
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def make_stacker(c_value: float, max_iter: int = 500):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c_value, solver="lbfgs", max_iter=max_iter),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s2-dev", required=True)
    parser.add_argument("--s1-dev", required=True)
    parser.add_argument("--s2-test", required=True)
    parser.add_argument("--s1-test", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--run-name", default="final-lstm-s1-stacking")
    parser.add_argument("--select-metric", choices=("accuracy", "macro_f1"),
                        default="accuracy")
    parser.add_argument("--validation-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--c-grid", type=float, nargs="+",
                        default=[0.001, 0.01, 0.1, 1.0, 10.0])
    args = parser.parse_args()

    dev_ids, dev_s2, dev_s1, dev_y, class_names = load_pair(
        args.s2_dev, args.s1_dev, "stacking-dev"
    )
    test_ids, test_s2, test_s1, test_y, test_class_names = load_pair(
        args.s2_test, args.s1_test, "stacking-test"
    )
    if class_names != test_class_names:
        raise ValueError("Development and test class orders disagree")
    if np.intersect1d(dev_ids, test_ids).size:
        raise ValueError("Development and test dumps share parcel ids")
    if not 0.0 < args.validation_fraction < 1.0:
        raise ValueError("--validation-fraction must be in (0, 1)")
    if not args.c_grid or any(value <= 0 for value in args.c_grid):
        raise ValueError("--c-grid values must all be positive")

    x_dev = stacking_features(dev_s2, dev_s1)
    x_test = stacking_features(test_s2, test_s1)
    train_idx, validation_idx = train_test_split(
        np.arange(len(dev_y)), test_size=args.validation_fraction,
        random_state=args.seed, stratify=dev_y,
    )

    search = []
    for c_value in args.c_grid:
        model = make_stacker(c_value)
        model.fit(x_dev[train_idx], dev_y[train_idx])
        validation_pred = model.predict(x_dev[validation_idx])
        row = {
            "C": float(c_value),
            "validation_accuracy": float(
                accuracy_score(dev_y[validation_idx], validation_pred)
            ),
            "validation_macro_f1": float(
                f1_score(
                    dev_y[validation_idx], validation_pred,
                    average="macro", zero_division=0,
                )
            ),
        }
        search.append(row)
        print(json.dumps(row))

    metric_key = f"validation_{args.select_metric}"
    chosen = max(search, key=lambda row: row[metric_key])
    final_model = make_stacker(chosen["C"], max_iter=750)
    final_model.fit(x_dev, dev_y)
    test_probs = final_model.predict_proba(x_test).astype(np.float32)
    classifier = final_model.named_steps["logisticregression"]
    scaler = final_model.named_steps["standardscaler"]
    test_pred = classifier.classes_[test_probs.argmax(axis=1)]

    output_root = Path(args.output_dir)
    metrics = save_model_results(
        output_root, args.run_name, test_y, test_pred,
        [str(parcel_id) for parcel_id in test_ids], class_names,
        {
            "model_type": "logistic_stacking",
            "components": ["sentinel_2_lstm", "sentinel_1_temporal_transformer"],
            "features": "standardized_centered_log_probabilities",
            "selected_C": chosen["C"],
            "selection_metric": args.select_metric,
            "selection_region": "frh03",
            "validation_fraction": args.validation_fraction,
            "random_seed": args.seed,
        },
        {
            "region": "frh04", "held_out": True,
            "class_names": class_names, "sample_count": int(len(test_y)),
        },
    )
    run_dir = output_root / args.run_name
    np.savez_compressed(
        run_dir / "probabilities.npz", ids=test_ids, y_true=test_y,
        probs=test_probs, class_names=np.asarray(class_names),
    )
    (run_dir / "stacking_search.json").write_text(
        json.dumps(
            {
                "selection_metric": args.select_metric,
                "chosen": chosen,
                "development_region": "frh03",
                "test_region": "frh04",
                "validation_fraction": args.validation_fraction,
                "random_seed": args.seed,
                "candidates": search,
                "classes": classifier.classes_.astype(int).tolist(),
                "scaler_mean": scaler.mean_.tolist(),
                "scaler_scale": scaler.scale_.tolist(),
                "coefficients": classifier.coef_.tolist(),
                "intercept": classifier.intercept_.tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("Chosen development configuration:", json.dumps(chosen))
    print("Held-out metrics:", json.dumps(metrics, sort_keys=True))
    print("Saved stacking artifacts to", run_dir)


if __name__ == "__main__":
    main()
