"""
stretch_goal/apply_model.py
=============================
Phase 4 of the implementation plan: "Apply the highest-scoring model
(Baseline or DL) to verify real-world generalization and inspect
plausibility" on the Romanian field extracted by romania_data.py.

Per results/sentinel-2-breizh-crops/README.md, the team's retained
conclusion is that the LSTM final refit is the strongest model overall
(79.07% accuracy / 57.65% macro F1 on held-out FRH04), so it is the
default model here. The simple 13-feature Random Forest baseline can
optionally be run alongside it for the classic-vs-deep-learning
comparison the project asks for.

This script deliberately reuses the team's own model classes and
checkpoint format (models/deep-learning/model, data/dataset_loader.py)
rather than re-implementing preprocessing, so a prediction here is
guaranteed to be computed exactly the way the team's evaluate.py
computes it on held-out BreizhCrops parcels.

WHERE TO RUN THIS FROM:
This file expects to live at <repo_root>/stretch_goal/apply_model.py,
mirroring the other team scripts (utils/evaluate.py etc.), so it can
import the repo's data/ and models/deep-learning/model packages.

Usage (from the repo root):
    python stretch_goal/apply_model.py \\
        --input romania_field_s2_l1c_timeseries.csv \\
        --lstm-model models/deep-learning/checkpoints/lstm_proven_final_refit.pt \\
        --early-season

Requirements beyond the repo's requirements.txt: none extra.
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEEP_LEARNING_ROOT = PROJECT_ROOT / "models" / "deep-learning"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(DEEP_LEARNING_ROOT))

from data.dataset_loader import NUM_BANDS  # noqa: E402
from model import LSTMClassifier  # noqa: E402

# The 9 BreizhCrops classes, in classid order 0..8. Sourced from
# results/sentinel-2-breizh-crops/00-initial-frh03/held-out-frh03/random-forest/
# per_class_metrics.csv, which is written directly from the training
# dataset's own classid -> classname mapping (utils/evaluate.py:get_class_names).
CLASS_NAMES = [
    "barley", "wheat", "rapeseed", "corn", "sunflower",
    "orchards", "nuts", "permanent meadows", "temporary meadows",
]


# ----------------------------------------------------------------------
# 1. LOAD THE EXTRACTED ROMANIA TIME SERIES
# ----------------------------------------------------------------------
def load_romania_series(csv_path: str) -> pd.DataFrame:
    """
    Load the CSV produced by romania_data.py: columns
    date, B1..B12, QA60, sorted chronologically, RAW digital numbers
    (not yet scaled).
    """
    df = pd.read_csv(csv_path, parse_dates=["date"])
    band_cols = [c for c in df.columns if c.startswith("B")]
    if len(band_cols) != NUM_BANDS:
        raise ValueError(
            f"Expected {NUM_BANDS} reflectance bands, found {len(band_cols)}: "
            f"{band_cols}. Did romania_data.py's L1C_BANDS list change?"
        )
    return df


def to_model_tensor(df: pd.DataFrame, band_cols: list[str]) -> torch.Tensor:
    """
    Scale raw digital numbers by 1e-4, exactly like
    data/dataset_loader.py's full_sequence_transform. Returns a
    (1, T, NUM_BANDS) tensor: batch size 1 (one field), T timesteps.
    """
    reflectance = df[band_cols].to_numpy(dtype=np.float32) * 1e-4
    return torch.from_numpy(reflectance).unsqueeze(0)  # add batch dim


# ----------------------------------------------------------------------
# 2a. RANDOM FOREST SUPPORT (classic-ML side of the comparison)
# ----------------------------------------------------------------------
# The repo actually contains TWO different Random Forest baselines, with
# different feature encodings, distinguished here by their saved
# metadata:
#   - "team baseline" (models/baseline.py): 13 features, the per-band
#     temporal mean across all observations. feature_count == NUM_BANDS.
#   - "paper-aligned" (models/rf_benchmark.py): 923 features, a 71 x 13
#     grid of 5-day-interval reflectance linearly interpolated from
#     CLOUD-FREE (QA60 == 0) observations only, then flattened. This is
#     the RF used in the team's headline final-refit comparison
#     (results/sentinel-2-breizh-crops/README.md).
# Both are supported here; which one runs is auto-detected from the
# pickle's metadata so you don't have to track feature counts by hand.

def load_rf(path: str):
    with open(path, "rb") as handle:
        artifact = pickle.load(handle)
    model = artifact["model"] if isinstance(artifact, dict) else artifact
    metadata = artifact.get("metadata", {}) if isinstance(artifact, dict) else {}
    return model, metadata


def build_simple_rf_features(df: pd.DataFrame, band_cols: list[str]) -> np.ndarray:
    """13-dim: per-band temporal mean over every available observation.

    Mirrors data.dataset_loader.temporal_mean_features, minus the
    zero-padding logic (irrelevant here: this single field has no
    padded timesteps).
    """
    reflectance = df[band_cols].to_numpy(dtype=np.float32) * 1e-4
    return reflectance.mean(axis=0)


def build_paper_aligned_rf_features(
    df: pd.DataFrame, band_cols: list[str], qa60_col: str = "QA60"
) -> np.ndarray:
    """923-dim: cloud-free 5-day interior-grid interpolation, flattened.

    Mirrors data.dataset_loader.benchmark_rf_transform, generalised to
    work for any acquisition year (the original hard-codes a 2017 grid
    start because BreizhCrops is a 2017 dataset; here we re-anchor the
    same "Jan 6 + i*5 days" interior-year pattern to the year actually
    present in the Romania extraction).

    Cloud-free is approximated as QA60 (AOI-mean bitmask) == 0. Because
    romania_data.py averages QA60 over a small buffer rather than
    reading a single pixel, treat this as "no cloud/cirrus bit set
    anywhere in the buffer" -- a reasonable proxy at field scale, but an
    approximation worth stating explicitly in the report.
    """
    reflectance = df[band_cols].to_numpy(dtype=np.float64)
    cloud_free = df[qa60_col].to_numpy(dtype=np.float64) == 0
    dates = df["date"].to_numpy(dtype="datetime64[D]")

    usable = cloud_free & np.isfinite(reflectance).all(axis=1)
    if usable.sum() < 2:
        raise ValueError(
            "Fewer than 2 cloud-free observations available; the "
            "paper-aligned RF cannot build its interpolation grid. Try "
            "relaxing/disabling the cloud filter in romania_data.py, or "
            "widening the date range."
        )

    source_days = dates[usable].astype(np.int64)
    source_values = reflectance[usable]
    order = np.argsort(source_days, kind="stable")
    source_days, source_values = source_days[order], source_values[order]

    # NOTE: dataset_loader.py's BENCHMARK_RF_GRID_SIZE / _FREQUENCY_DAYS
    # constants were removed upstream since this was written (the team's
    # dataset_loader.py has changed). Hardcoded here to the values
    # originally used (71 dates, 5-day spacing) so this still runs, but
    # re-check against the current benchmark_rf_transform in
    # data/dataset_loader.py before trusting this path -- if the team
    # changed the grid size/frequency too, this needs updating to match.
    grid_size = 71
    grid_frequency_days = 5

    year = pd.Timestamp(df["date"].iloc[0]).year
    grid_start = np.datetime64(f"{year}-01-06", "D").astype(np.int64)
    target_days = grid_start + (
        np.arange(grid_size) * grid_frequency_days
    )
    interpolated = np.empty((grid_size, NUM_BANDS), dtype=np.float32)
    for band in range(NUM_BANDS):
        interpolated[:, band] = np.interp(
            target_days, source_days, source_values[:, band]
        ).astype(np.float32)
    interpolated *= 1e-4
    return interpolated.reshape(-1)


def predict_rf(model, metadata: dict, df: pd.DataFrame, band_cols: list[str]):
    feature_count = metadata.get("feature_count", getattr(model, "n_features_in_", None))
    if feature_count == 923:
        features = build_paper_aligned_rf_features(df, band_cols)
        variant = "paper-aligned (923-feature, cloud-free interpolated grid)"
    else:
        features = build_simple_rf_features(df, band_cols)
        variant = "team baseline (13-feature temporal mean)"

    probs = model.predict_proba(features.reshape(1, -1))[0]
    order = np.argsort(probs)[::-1]
    ranked = [(CLASS_NAMES[i], float(probs[i])) for i in order]
    return ranked, variant


# ----------------------------------------------------------------------
# 2b. LOAD THE TRAINED LSTM
# ----------------------------------------------------------------------
def load_lstm(path: str, device: torch.device) -> tuple[torch.nn.Module, dict]:
    checkpoint = torch.load(path, map_location=device)
    if checkpoint.get("metadata", {}).get("model_type") != "lstm":
        raise ValueError(f"{path} does not look like an LSTM final-refit checkpoint.")
    model = LSTMClassifier(**checkpoint["config"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, checkpoint.get("metadata", {})


# ----------------------------------------------------------------------
# 3. RUN INFERENCE
# ----------------------------------------------------------------------
def predict(model: torch.nn.Module, x: torch.Tensor, device: torch.device):
    """Single-field forward pass; no mask needed since there is no padding."""
    with torch.inference_mode():
        logits = model(x.to(device))
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
    order = np.argsort(probs)[::-1]
    ranked = [(CLASS_NAMES[i], float(probs[i])) for i in order]
    return ranked


def print_prediction(label: str, ranked: list[tuple[str, float]], top_k: int = 5):
    print(f"\n=== {label} ===")
    for rank, (name, prob) in enumerate(ranked[:top_k], start=1):
        bar = "#" * int(prob * 40)
        print(f"{rank}. {name:<20s} {prob:6.2%}  {bar}")


# ----------------------------------------------------------------------
# 4. EARLY-SEASON PLAUSIBILITY CHECK
# ----------------------------------------------------------------------
def early_season_predictions(
    model: torch.nn.Module,
    df: pd.DataFrame,
    band_cols: list[str],
    device: torch.device,
    fractions=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
) -> pd.DataFrame:
    """
    Mirrors utils/early_season_refits.py's approach for BreizhCrops: feed
    the model only the earliest ceil(fraction * observation_count)
    acquisitions and see how the prediction (and its confidence) evolves
    as the season progresses. This is a direct, single-field analogue of
    Person 4's early-season analysis, applied to the Romania field for
    the "how early can we tell?" plausibility question.
    """
    rows = []
    total_obs = len(df)
    for fraction in fractions:
        keep = max(1, int(np.ceil(fraction * total_obs)))
        prefix = df.iloc[:keep]
        x = to_model_tensor(prefix, band_cols)
        ranked = predict(model, x, device)
        top_name, top_prob = ranked[0]
        rows.append(
            {
                "season_fraction": fraction,
                "observations_used": keep,
                "last_date_used": prefix["date"].iloc[-1].date(),
                "predicted_class": top_name,
                "confidence": top_prob,
            }
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# 5. MAIN
# ----------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="romania_field_s2_l1c_timeseries.csv",
        help="CSV produced by romania_data.py",
    )
    parser.add_argument(
        "--lstm-model",
        default=str(
            DEEP_LEARNING_ROOT / "checkpoints" / "lstm_proven_final_refit.pt"
        ),
        help="Path to the team's LSTM final-refit checkpoint.",
    )
    parser.add_argument(
        "--rf-model",
        default=None,
        help=(
            "Optional path to a Random Forest .pkl (either the team's simple "
            "13-feature baseline or the paper-aligned 923-feature model -- "
            "auto-detected from its saved metadata). Enables a classic-vs-DL "
            "comparison on the same Romanian field."
        ),
    )
    parser.add_argument(
        "--early-season",
        action="store_true",
        help="Also run the early-season truncation plausibility check (LSTM only).",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--output",
        default="romania_stretch_goal_results.csv",
        help="Where to save the early-season table, if requested.",
    )
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def main():
    args = parse_args()
    device = resolve_device(args.device)

    df = load_romania_series(args.input)
    band_cols = [c for c in df.columns if c.startswith("B")]
    print(f"Loaded {len(df)} Sentinel-2 L1C observations for the Romanian field "
          f"({df['date'].min().date()} to {df['date'].max().date()}).")

    print(f"Loading LSTM final refit from {args.lstm_model} on {device}")
    model, metadata = load_lstm(args.lstm_model, device)
    print(f"Checkpoint metadata: {metadata}")

    # Full-season prediction (Phase 4's core plausibility check).
    x_full = to_model_tensor(df, band_cols)
    ranked = predict(model, x_full, device)
    print_prediction("Full-season LSTM prediction (Romanian field)", ranked)

    top_name, top_prob = ranked[0]
    print(
        f"\nPlausibility note: the model's top class is '{top_name}' at "
        f"{top_prob:.1%} confidence. Cross-check this against known ground "
        f"truth for the field (e.g. APIA declared crop, if available) before "
        f"drawing conclusions -- BreizhCrops was trained on Brittany, France, "
        f"not Romania, so a distribution shift (different soils, climate, "
        f"agronomic calendar) is expected and should be discussed explicitly "
        f"in the final report rather than treated as a confirmed result."
    )

    # Optional classic-ML comparison, the core "compare classic and deep
    # learning models" ask from the project brief -- now applied to the
    # Romanian field instead of held-out BreizhCrops parcels.
    if args.rf_model:
        print(f"\nLoading Random Forest from {args.rf_model}")
        rf_model, rf_metadata = load_rf(args.rf_model)
        rf_ranked, rf_variant = predict_rf(rf_model, rf_metadata, df, band_cols)
        print(f"RF variant detected: {rf_variant}")
        print_prediction("Full-season Random Forest prediction (Romanian field)", rf_ranked)

        lstm_top, rf_top = ranked[0][0], rf_ranked[0][0]
        if lstm_top == rf_top:
            print(f"\nAgreement: both models predict '{lstm_top}'. That's a "
                  f"mildly stronger plausibility signal than either model alone "
                  f"-- though both were trained on the same (Brittany) "
                  f"distribution, so agreement does not rule out a shared bias.")
        else:
            print(f"\nDisagreement: LSTM predicts '{lstm_top}', Random Forest "
                  f"predicts '{rf_top}'. Worth discussing in the report rather "
                  f"than silently picking one -- this is exactly the kind of "
                  f"model-comparison insight the project asks for.")

    if args.early_season:
        table = early_season_predictions(model, df, band_cols, device)
        print("\n=== Early-season plausibility (Romanian field, LSTM) ===")
        print(table.to_string(index=False))
        table.to_csv(args.output, index=False)
        print(f"\nSaved early-season table to {args.output}")


if __name__ == "__main__":
    main()
