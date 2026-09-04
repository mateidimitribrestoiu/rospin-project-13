"""Turn the exported Sentinel-1 CSV chunks into one compact array file per region.

Input: the ``s1_<region>_<NNN>.csv`` files written by ``extract_s1.py``
(long format ``id,date,VV,VH``, one row per parcel per acquisition).

Output: ``s1_<region>.npz`` holding every parcel's time series in a flat,
offset-indexed layout (variable-length sequences, no padding on disk):

    ids       int64  [N]        parcel id
    classids  int64  [N]        BreizhCrops label
    offsets   int64  [N + 1]    row i occupies [offsets[i], offsets[i+1])
    doy       int16  [R]        day of year, 1..366, sorted per parcel
    vv, vh    float32[R]        backscatter in dB

The labels are baked in here so that training never needs the 1.6 GB BreizhCrops
HDF5 file - only this .npz.

Usage (Colab):

    !python stretch_goal/build_s1_dataset.py --csv-dir /content/drive/MyDrive/s1_export \
        --out-dir /content/drive/MyDrive/s1_dataset --regions frh01 frh02 frh03 frh04
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from breizhcrops import BreizhCrops  # noqa: E402


def read_region_csvs(csv_dir: Path, region: str) -> pd.DataFrame:
    files = sorted(csv_dir.glob(f"s1_{region}_*.csv"))
    if not files:
        raise FileNotFoundError(f"No s1_{region}_*.csv under {csv_dir}")
    frames = []
    for path in files:
        df = pd.read_csv(path, usecols=["id", "date", "VV", "VH"])
        if df.empty:
            continue
        doy = pd.to_datetime(df["date"], format="%Y-%m-%d").dt.dayofyear
        frames.append(
            pd.DataFrame(
                {
                    "id": df["id"].astype(np.int64),
                    "doy": doy.astype(np.int16),
                    "vv": df["VV"].astype(np.float32),
                    "vh": df["VH"].astype(np.float32),
                }
            )
        )
    print(f"  read {len(files)} csv files")
    return pd.concat(frames, ignore_index=True)


def region_labels(region: str, data_root: str) -> pd.DataFrame:
    """id -> classid from BreizhCrops (downloads the region once)."""
    index = BreizhCrops(region=region, root=data_root).index
    return (
        index[["id", "classid", "classname"]]
        .drop_duplicates("id")
        .astype({"id": np.int64, "classid": np.int64})
    )


def build_region(csv_dir: Path, out_dir: Path, region: str, data_root: str) -> None:
    print(f"[{region}] reading csv chunks ...")
    obs = read_region_csvs(csv_dir, region)
    print(f"[{region}] {len(obs):,} raw observations")

    # Two same-day passes can both cover a parcel; average them.
    obs = obs.groupby(["id", "doy"], as_index=False)[["vv", "vh"]].mean()
    obs = obs.sort_values(["id", "doy"], kind="stable")

    labels = region_labels(region, data_root)
    known = obs["id"].isin(set(labels["id"]))
    if not known.all():
        print(f"[{region}] dropping {(~known).sum():,} rows with unknown parcel ids")
        obs = obs[known]

    counts = obs.groupby("id", sort=True).size()
    ids = counts.index.to_numpy(dtype=np.int64)
    offsets = np.zeros(len(ids) + 1, dtype=np.int64)
    np.cumsum(counts.to_numpy(dtype=np.int64), out=offsets[1:])

    label_map = labels.set_index("id")["classid"]
    classids = label_map.reindex(ids).to_numpy(dtype=np.int64)

    missing = len(labels) - len(ids)
    print(f"[{region}] {len(ids):,} parcels with S1 data "
          f"({missing:,} of {len(labels):,} BreizhCrops parcels have none)")
    print(f"[{region}] observations per parcel: "
          f"min={counts.min()} median={int(counts.median())} max={counts.max()}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"s1_{region}.npz"
    np.savez_compressed(
        out_path,
        ids=ids,
        classids=classids,
        offsets=offsets,
        doy=obs["doy"].to_numpy(dtype=np.int16),
        vv=obs["vv"].to_numpy(dtype=np.float32),
        vh=obs["vh"].to_numpy(dtype=np.float32),
    )
    print(f"[{region}] wrote {out_path} "
          f"({out_path.stat().st_size / 1e6:.1f} MB)\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "data"),
                        help="BreizhCrops root, used only to read the labels.")
    parser.add_argument("--regions", nargs="+",
                        default=["frh01", "frh02", "frh03", "frh04"])
    args = parser.parse_args()

    for region in args.regions:
        build_region(Path(args.csv_dir), Path(args.out_dir), region, args.data_root)


if __name__ == "__main__":
    main()
