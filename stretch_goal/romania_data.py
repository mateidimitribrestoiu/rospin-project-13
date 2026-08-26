import ee
import pandas as pd
import numpy as np



GEE_PROJECT = None

FIELD_LAT = 44.3136283
FIELD_LON = 27.2395636

BUFFER_RADIUS_M = 50

START_DATE = "2023-04-01"
END_DATE = "2023-10-31"

BANDS = ["B2", "B3", "B4", "B8"]

MAX_CLOUD_PERCENT = 60

SR_SCALE_FACTOR = 10000.0

REDUCTION_SCALE_M = 10

def initialize_gee(project: str | None = None) -> None:
    try:
        if project:
            ee.Initialize(project=project)
        else:
            ee.Initialize()
        print("[GEE] Initialized successfully.")
    except Exception as e:
        print("[GEE] Initialize failed, attempting authentication flow...")
        ee.Authenticate()
        if project:
            ee.Initialize(project=project)
        else:
            ee.Initialize()
        print("[GEE] Initialized successfully after authentication.")


def build_aoi(lat: float, lon: float, buffer_m: float) -> ee.Geometry:
    point = ee.Geometry.Point([lon, lat])
    aoi = point.buffer(buffer_m)
    return aoi


def mask_s2_clouds(image: ee.Image) -> ee.Image:
    qa = image.select("QA60")

    cloud_bit = 1 << 10
    cirrus_bit = 1 << 11

    clear_mask = (
        qa.bitwiseAnd(cloud_bit).eq(0)
        .And(qa.bitwiseAnd(cirrus_bit).eq(0))
    )

    return image.updateMask(clear_mask)


def get_s2_collection(
    aoi: ee.Geometry, start_date: str, end_date: str
) -> ee.ImageCollection:
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lte("CLOUDY_PIXEL_PERCENTAGE", MAX_CLOUD_PERCENT))
        .map(mask_s2_clouds)
        .select(BANDS + ["QA60"])
    )
    return collection


def _extract_mean_feature(image: ee.Image, aoi: ee.Geometry) -> ee.Feature:
    stats = image.select(BANDS).reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=aoi,
        scale=REDUCTION_SCALE_M,
        maxPixels=1e9,
        bestEffort=True,
    )

    date_str = image.date().format("YYYY-MM-dd")

    return ee.Feature(None, stats).set("date", date_str)


def extract_time_series(
    collection: ee.ImageCollection, aoi: ee.Geometry
) -> pd.DataFrame:

    features = collection.map(lambda img: _extract_mean_feature(img, aoi))
    feature_collection = ee.FeatureCollection(features)

    info = feature_collection.getInfo()

    records = []
    for f in info["features"]:
        props = f["properties"]
        records.append(props)

    df = pd.DataFrame(records)

    if df.empty:
        print("[WARN] No images/features returned. Check AOI, date range, "
              "or cloud filter thresholds.")
        return df

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    df = df.dropna(subset=BANDS, how="all").reset_index(drop=True)

    for band in BANDS:
        df[band] = df[band] / SR_SCALE_FACTOR

    return df

def main() -> pd.DataFrame:
    initialize_gee(GEE_PROJECT)

    aoi = build_aoi(FIELD_LAT, FIELD_LON, BUFFER_RADIUS_M)
    print(f"[AOI] Buffered {BUFFER_RADIUS_M} m around "
          f"({FIELD_LAT}, {FIELD_LON})")

    collection = get_s2_collection(aoi, START_DATE, END_DATE)
    n_images = collection.size().getInfo()
    print(f"[S2] {n_images} images found between {START_DATE} and {END_DATE} "
          f"(cloud filter <= {MAX_CLOUD_PERCENT}%).")

    df = extract_time_series(collection, aoi)
    print(f"[RESULT] Extracted {len(df)} usable observations "
          f"(rows with valid, non-fully-masked reflectance).")

    if not df.empty:
        print(df.head())
        out_path = "romania_field_s2_timeseries.csv"
        df.to_csv(out_path, index=False)
        print(f"[SAVED] Time series written to {out_path}")

    return df


if __name__ == "__main__":
    main()