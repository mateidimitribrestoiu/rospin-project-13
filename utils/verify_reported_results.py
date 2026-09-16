"""Verify the compact metrics used by the report, slides and website."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "results" / "sentinel-1-fusion" / "04-final-lstm-s1-fusion"
ROMANIA = ROOT / "results" / "romania-dacia5-2021"

EXPECTED = {
    "s2-lstm": (0.7906764317288401, 0.5983107677211937, 0.5764838070246765, 0.7921849903352784),
    "s1-temporal": (0.7675224688860979, 0.5615310962277889, 0.5634461269540386, 0.7506569309981076),
    "alpha-macro": (0.7958063516401064, 0.595134360992634, 0.5837222503637016, 0.7878692104614795),
    "alpha-accuracy": (0.7987260834814948, 0.5971048297617447, 0.5822122010755347, 0.7954963670472857),
    "logistic-stacking": (0.8055116055262858, 0.5754807456288391, 0.5791878810487578, 0.8017763802660827),
}


def main() -> None:
    for run, expected in EXPECTED.items():
        payload = json.loads((FINAL / run / "metrics.json").read_text(encoding="utf-8-sig"))
        metrics = payload["metrics"]
        actual = tuple(metrics[key] for key in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"))
        if actual != expected:
            raise AssertionError(f"{run}: {actual} != {expected}")
        if metrics["sample_count"] != 122_614:
            raise AssertionError(f"{run}: unexpected sample count")

    support = pd.read_csv(FINAL / "logistic-stacking" / "showcase" / "support_sensitivity_metrics.csv")
    expected_macro = [0.5791878810487578, 0.7446701327769742, 0.860637551648762]
    if not all(abs(a - b) < 1e-12 for a, b in zip(support["Macro F1"], expected_macro)):
        raise AssertionError("support-sensitive macro-F1 table changed")

    predictions = pd.read_csv(ROMANIA / "supported_crop_predictions.csv")
    expected_romania = {
        "s2_temporal_transformer": (14, 15),
        "s2_lstm": (11, 15),
        "s2_temporal_plus_s1_frozen_alpha": (14, 15),
    }
    for model, (correct, total) in expected_romania.items():
        rows = predictions[predictions["model"] == model]
        if (int(rows["correct"].sum()), len(rows)) != (correct, total):
            raise AssertionError(f"{model}: Romanian result changed")

    print("Verified final French metrics, support views and Romanian 15-parcel results.")


if __name__ == "__main__":
    main()
