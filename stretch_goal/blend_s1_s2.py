"""Blend the Sentinel-2 and Sentinel-1 crop classifiers into one ensemble.

This is the "combine a Sentinel-1 model with one of our Sentinel-2 models" step:
each model predicts independently, and their per-parcel class probabilities are
mixed

    p = alpha * p_s2 + (1 - alpha) * p_s1

with a single weight ``alpha``. ``alpha`` is chosen on the DEVELOPMENT region
(frh03) and then applied unchanged to the held-out region (frh04), so the test
region never influences any choice.

Inputs are the ``.npz`` files written by ``utils/evaluate_fusion.py --dump-probs``
(``ids``, ``y_true``, ``probs``, ``class_names``). Parcels are matched by id, so
the two models may have enumerated them in different orders.

Usage::

    python stretch_goal/blend_s1_s2.py \
        --s2-dev  probs/s2_frh03.npz  --s1-dev  probs/s1_frh03.npz \
        --s2-test probs/s2_frh04.npz  --s1-test probs/s1_frh04.npz \
        --output-dir results/sentinel-1-fusion --run-name 03-ensemble
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Project root must come first: models/deep-learning/utils.py (a module) would
# otherwise shadow the repo-root utils/ package and break `from utils.evaluate`.
sys.path.insert(0, str(PROJECT_ROOT / "models" / "deep-learning"))
sys.path.insert(0, str(PROJECT_ROOT))

from utils.evaluate import save_model_results  # noqa: E402


def load_pair(s2_path: str, s1_path: str, label: str):
    """Load two probability dumps and align them on parcel id."""
    s2 = np.load(s2_path, allow_pickle=False)
    s1 = np.load(s1_path, allow_pickle=False)

    required = {"ids", "y_true", "probs", "class_names"}
    for sensor, dump in (("S2", s2), ("S1", s1)):
        missing = required.difference(dump.files)
        if missing:
            raise ValueError(f"[{label}] {sensor} dump is missing {sorted(missing)}")
        if len(np.unique(dump["ids"])) != len(dump["ids"]):
            raise ValueError(f"[{label}] {sensor} dump contains duplicate parcel ids")
        probs = dump["probs"]
        if probs.ndim != 2 or probs.shape[0] != len(dump["ids"]):
            raise ValueError(f"[{label}] {sensor} probability shape is invalid: {probs.shape}")
        if not np.isfinite(probs).all() or (probs < 0).any():
            raise ValueError(f"[{label}] {sensor} probabilities must be finite and non-negative")
        if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-4):
            raise ValueError(f"[{label}] {sensor} probabilities do not sum to one")

    if not np.array_equal(s2["class_names"], s1["class_names"]):
        raise ValueError(f"[{label}] class order disagrees between the two dumps")

    common = np.intersect1d(s2["ids"], s1["ids"])
    if len(common) == 0:
        raise ValueError(f"[{label}] the two dumps share no parcel ids")
    if len(common) != len(s2["ids"]) or len(common) != len(s1["ids"]):
        raise ValueError(
            f"[{label}] incomplete sensor coverage: S2={len(s2['ids']):,}, "
            f"S1={len(s1['ids']):,}, common={len(common):,}"
        )

    def take(dump):
        order = np.argsort(dump["ids"])
        pos = order[np.searchsorted(dump["ids"][order], common)]
        return dump["probs"][pos], dump["y_true"][pos]

    p_s2, y_s2 = take(s2)
    p_s1, y_s1 = take(s1)
    if not np.array_equal(y_s2, y_s1):
        raise ValueError(f"[{label}] labels disagree between the two dumps")

    print(f"[{label}] {len(common):,} parcels matched with complete coverage")
    return common, p_s2, p_s1, y_s2, [str(c) for c in s2["class_names"]]


def sweep(p_s2, p_s1, y, step: float):
    """Score every alpha on a grid; return the table."""
    if not 0.0 < step <= 1.0:
        raise ValueError("alpha step must be in (0, 1]")
    rows = []
    alphas = np.unique(np.append(np.arange(0.0, 1.0, step), 1.0))
    for alpha in alphas:
        pred = (alpha * p_s2 + (1.0 - alpha) * p_s1).argmax(axis=1)
        rows.append(
            {
                "alpha": float(alpha),
                "accuracy": float(accuracy_score(y, pred)),
                "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s2-dev", required=True)
    parser.add_argument("--s1-dev", required=True)
    parser.add_argument("--s2-test", required=True)
    parser.add_argument("--s1-test", required=True)
    parser.add_argument("--output-dir",
                        default=str(PROJECT_ROOT / "results" / "sentinel-1-fusion"))
    parser.add_argument("--run-name", default="03-ensemble")
    parser.add_argument("--select-metric", choices=("macro_f1", "accuracy"),
                        default="macro_f1",
                        help="Which development metric picks alpha.")
    parser.add_argument("--alpha-step", type=float, default=0.02)
    parser.add_argument("--dev-region", default="frh03")
    parser.add_argument("--test-region", default="frh04")
    parser.add_argument("--s2-component", default="sentinel_2_model")
    parser.add_argument("--s1-component", default="sentinel_1_model")
    args = parser.parse_args()

    print("=== development (choosing alpha) ===")
    dev_ids, dev_s2, dev_s1, dev_y, class_names = load_pair(
        args.s2_dev, args.s1_dev, "dev"
    )
    table = sweep(dev_s2, dev_s1, dev_y, args.alpha_step)

    best = max(table, key=lambda r: r[args.select_metric])
    best_acc = max(table, key=lambda r: r["accuracy"])
    alpha = best["alpha"]

    s2_only = next(r for r in table if abs(r["alpha"] - 1.0) < 1e-9)
    s1_only = next(r for r in table if abs(r["alpha"] - 0.0) < 1e-9)
    print(f"  S2 only  (alpha=1.00): acc {s2_only['accuracy']:.4f}  "
          f"macro-F1 {s2_only['macro_f1']:.4f}")
    print(f"  S1 only  (alpha=0.00): acc {s1_only['accuracy']:.4f}  "
          f"macro-F1 {s1_only['macro_f1']:.4f}")
    print(f"  best {args.select_metric} at alpha={alpha:.2f}: "
          f"acc {best['accuracy']:.4f}  macro-F1 {best['macro_f1']:.4f}")
    if abs(best_acc["alpha"] - alpha) > 1e-9:
        print(f"  (accuracy would peak at alpha={best_acc['alpha']:.2f}: "
              f"acc {best_acc['accuracy']:.4f}  macro-F1 {best_acc['macro_f1']:.4f})")

    print("\n=== held-out test (alpha frozen) ===")
    test_ids, test_s2, test_s1, test_y, test_class_names = load_pair(
        args.s2_test, args.s1_test, "test"
    )
    if class_names != test_class_names:
        raise ValueError("development and test class orders disagree")
    if np.intersect1d(dev_ids, test_ids).size:
        raise ValueError("development and test probability dumps share parcel ids")
    blended = alpha * test_s2 + (1.0 - alpha) * test_s1
    y_pred = blended.argmax(axis=1)

    metrics = save_model_results(
        args.output_dir,
        args.run_name,
        test_y,
        y_pred,
        [str(parcel_id) for parcel_id in test_ids],
        class_names,
        {
            "model_type": "ensemble",
            "components": [args.s2_component, args.s1_component],
            "blend": "p = alpha * p_s2 + (1 - alpha) * p_s1",
            "alpha": alpha,
            "alpha_selected_on": args.dev_region,
            "alpha_selection_metric": args.select_metric,
        },
        {
            "region": args.test_region,
            "held_out": True,
            "class_names": class_names,
            "sample_count": int(len(test_y)),
        },
    )

    out_dir = Path(args.output_dir) / args.run_name
    np.savez_compressed(
        out_dir / "probabilities.npz",
        ids=test_ids,
        y_true=test_y,
        probs=blended.astype(np.float32),
        class_names=np.array(class_names),
        alpha=np.float32(alpha),
    )
    (out_dir / "alpha_sweep.json").write_text(
        json.dumps(
            {
                "select_metric": args.select_metric,
                "chosen_alpha": alpha,
                "development_region": args.dev_region,
                "sweep": table,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Held-out reference points, so the ensemble gain is unambiguous.
    for name, probs in (("S2 only", test_s2), ("S1 only", test_s1)):
        pred = probs.argmax(axis=1)
        print(f"  {name:9} acc {accuracy_score(test_y, pred):.4f}  "
              f"macro-F1 {f1_score(test_y, pred, average='macro', zero_division=0):.4f}")
    print(f"  ENSEMBLE  acc {metrics['accuracy']:.4f}  "
          f"macro-F1 {metrics['macro_f1']:.4f}  (alpha={alpha:.2f})")
    print(f"\nSaved to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
