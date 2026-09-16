"""
stretch_goal/romania_data.py
=============================
Pulls a raw Sentinel-2 L1C (top-of-atmosphere) time series for a Romanian
agricultural field from Google Earth Engine, in the exact band layout the
team's models were trained on (see data/dataset_loader.py), and writes it
to a CSV that stretch_goal/apply_model.py consumes.

WHY L1C, NOT SURFACE REFLECTANCE (SR):
BreizhCrops (data/dataset_loader.py, NUM_BANDS = 13) trains on
COPERNICUS-style Sentinel-2 **L1C** reflectance: 13 bands B1..B12 in
acquisition order, scaled by 1e-4. That is NOT the same product as
COPERNICUS/S2_SR_HARMONIZED (atmospherically corrected surface
reflectance), which also drops the B10 cirrus band. Feeding L2A/SR data
into a model trained on L1C would silently shift every input feature.
This script therefore pulls COPERNICUS/S2_HARMONIZED (the harmonized L1C
/ TOA collection) instead.

WHY NO CLOUD MASKING BY DEFAULT:
The BreizhCrops paper notes its data is "positively biased by clouds" --
i.e. the archived training sequences are NOT cloud-filtered. The models
(LSTM, Transformer, and the simple 13-feature RF baseline) were all
trained on that same unfiltered distribution via
data.dataset_loader.full_sequence_transform, which just scales the raw
bands and does nothing else. To keep the Romania inference data
consistent with what the models actually saw during training, we do NOT
drop cloudy pixels by default here either. We DO keep the QA60 band
alongside the reflectance so a cloud-aware model (the paper-aligned
923-feature RF, which filters on QA60 == 0) can still use it downstream.

Usage:
    python stretch_goal/romania_data.py

Requirements:
    pip install earthengine-api pandas numpy
    earthengine authenticate   # once, before first run
"""

from __future__ import annotations

import ee
import pandas as pd


# ----------------------------------------------------------------------
# 1. CONFIGURATION
# ----------------------------------------------------------------------
GEE_PROJECT = "proiect-13-506621"  # set to your GEE cloud project id if ee.Initialize() fails

FIELD_LAT = 44.3136283
FIELD_LON = 27.2395636
BUFFER_RADIUS_M = 50  # small buffer, aims to sit inside a single field parcel

START_DATE = "2023-04-01"
END_DATE = "2023-10-31"

# Sentinel-2 L1C reflectance bands in the SAME order as BreizhCrops
# (data/dataset_loader.py: "13 spectral bands... in acquisition order").
# This order matters: it must line up column-for-column with what
# full_sequence_transform / benchmark_rf_transform expect.
L1C_BANDS = [
    "B1", "B2", "B3", "B4", "B5", "B6",
    "B7", "B8", "B8A", "B9", "B10", "B11", "B12",
]

REDUCTION_SCALE_M = 20  # matches the coarsest band (B1/B9/B10 are 60m,
                        # most others 10-20m); GEE resamples as needed.

# Optional: an aggressive per-scene cloud filter, OFF by default so the
# extracted series matches the (unfiltered) training distribution. Turn
# this on only for a side-by-side sensitivity check, not for the primary
# inference run.
APPLY_SCENE_CLOUD_FILTER = False
MAX_CLOUD_PERCENT = 80


# ----------------------------------------------------------------------
# 2. GEE INITIALIZATION
# ----------------------------------------------------------------------
def initialize_gee(project: str | None = None) -> None:
    try:
        ee.Initialize(project=project) if project else ee.Initialize()
        print("[GEE] Initialized successfully.")
    except Exception:
        print("[GEE] Initialize failed, attempting authentication flow...")
        ee.Authenticate()
        ee.Initialize(project=project) if project else ee.Initialize()
        print("[GEE] Initialized successfully after authentication.")


# ----------------------------------------------------------------------
# 3. AREA OF INTEREST
# ----------------------------------------------------------------------
def build_aoi(lat: float, lon: float, buffer_m: float) -> ee.Geometry:
    return ee.Geometry.Point([lon, lat]).buffer(buffer_m)  # GEE wants [lon, lat]


# ----------------------------------------------------------------------
# 4. LOAD THE L1C COLLECTION (NO CLOUD MASKING BY DEFAULT)
# ----------------------------------------------------------------------
def get_s2_l1c_collection(
    aoi: ee.Geometry, start_date: str, end_date: str
) -> ee.ImageCollection:
    """
    Load COPERNICUS/S2_HARMONIZED (L1C / TOA), filtered by AOI and date.

    Deliberately mirrors data/dataset_loader.py's full_sequence_transform:
    no per-pixel or per-scene cloud filtering is applied here, so the
    Romania series matches the same (uncloud-masked) distribution the
    models were trained on. QA60 is kept as a column so a cloud-aware
    consumer (e.g. the paper-aligned RF) can filter later if needed.
    """
    collection = (
        ee.ImageCollection("COPERNICUS/S2_HARMONIZED")
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
    )
    if APPLY_SCENE_CLOUD_FILTER:
        collection = collection.filter(
            ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", MAX_CLOUD_PERCENT)
        )
    return collection.select(L1C_BANDS + ["QA60"])


# ----------------------------------------------------------------------
# 5. EXTRACT THE TIME SERIES (AOI MEAN PER IMAGE)
# ----------------------------------------------------------------------
def _extract_mean_feature(image: ee.Image, aoi: ee.Geometry) -> ee.Feature:
    stats = image.select(L1C_BANDS).reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=aoi,
        scale=REDUCTION_SCALE_M,
        maxPixels=1e9,
        bestEffort=True,
    )
    # QA60 is a bitmask, not something to average meaningfully per-pixel,
    # but the modal/mean value over a small AOI is still a useful summary
    # for deciding whether a whole acquisition was cloud-contaminated.
    qa60 = image.select("QA60").reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=aoi,
        scale=60,
        maxPixels=1e9,
        bestEffort=True,
    )
    stats = stats.set("QA60", qa60.get("QA60"))
    date_str = image.date().format("YYYY-MM-dd")
    return ee.Feature(None, stats).set("date", date_str)


def extract_time_series(
    collection: ee.ImageCollection, aoi: ee.Geometry
) -> pd.DataFrame:
    features = collection.map(lambda img: _extract_mean_feature(img, aoi))
    info = ee.FeatureCollection(features).getInfo()

    records = [f["properties"] for f in info["features"]]
    df = pd.DataFrame(records)

    if df.empty:
        print("[WARN] No images/features returned. Check AOI/date range.")
        return df

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # A fully-masked AOI (all reflectance bands NaN) means the scene had
    # no valid pixels here at all (e.g. off swath edge) -- drop those,
    # but keep everything else, clouds included, to match training data.
    df = df.dropna(subset=L1C_BANDS, how="all").reset_index(drop=True)

    # Reorder columns: date, 13 reflectance bands (in training order), QA60.
    df = df[["date"] + L1C_BANDS + ["QA60"]]

    return df


# ----------------------------------------------------------------------
# 6. MAIN
# ----------------------------------------------------------------------
def main() -> pd.DataFrame:
    initialize_gee(GEE_PROJECT)

    aoi = build_aoi(FIELD_LAT, FIELD_LON, BUFFER_RADIUS_M)
    print(f"[AOI] Buffered {BUFFER_RADIUS_M} m around ({FIELD_LAT}, {FIELD_LON})")

    collection = get_s2_l1c_collection(aoi, START_DATE, END_DATE)
    n_images = collection.size().getInfo()
    print(f"[S2] {n_images} L1C images found between {START_DATE} and {END_DATE} "
          f"(cloud filter {'ON' if APPLY_SCENE_CLOUD_FILTER else 'OFF'}).")

    df = extract_time_series(collection, aoi)
    print(f"[RESULT] Extracted {len(df)} usable observations.")

    if not df.empty:
        print(df.head())
        out_path = "romania_field_s2_l1c_timeseries.csv"
        df.to_csv(out_path, index=False)
        print(f"[SAVED] Raw L1C time series written to {out_path}")
        print("NOTE: reflectance values are still RAW DIGITAL NUMBERS here "
              "(not yet *1e-4). apply_model.py applies that scaling at "
              "model-input time, matching data/dataset_loader.py exactly.")

    return df


if __name__ == "__main__":
    main()