"""Extract per-parcel Sentinel-1 GRD time series for the BreizhCrops parcels.

Builds the Sentinel-1 side of the S1/S2 ensemble. For each BreizhCrops region it
takes the parcel polygons (shipped with the dataset), reduces them to centroids,
**spatially sorts** them (Morton order) so each export chunk covers a compact
area, and samples ``COPERNICUS/S1_GRD`` VV/VH backscatter (sigma-0 in dB) at
every 2017 acquisition that covers the point.

Output: a LONG CSV per chunk -

    id,date,VV,VH

Phase 2 pivots this into per-parcel ``(s1_x[T,3], s1_doy[T])`` arrays keyed by
the same parcel ``id`` that ``FusionDataset`` / the S1 source contract use.

Workflow on Colab
-----------------
Authenticate once in a normal cell:

    import ee
    ee.Authenticate()
    ee.Initialize(project="YOUR_PROJECT_ID")

**Always --test first** (cheap, synchronous, prints real rows):

    !python stretch_goal/extract_s1.py --region frh04 --project YOUR_ID --test 200

Only if that prints sensible VV/VH numbers, run the real export:

    !python stretch_goal/extract_s1.py --region frh04 --project YOUR_ID \
        --orbit ASCENDING --drive-folder s1_export

Exports land in Google Drive under ``--drive-folder`` (one CSV per chunk). If a
run dies, note which chunk indices finished and pass ``--start-chunk N``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import ee  # noqa: E402
import numpy as np  # noqa: E402
import geopandas as gpd  # noqa: E402
from breizhcrops import BreizhCrops  # noqa: E402

S1_START = "2017-01-01"
S1_END = "2018-01-01"


def grid_chunks(points: gpd.GeoDataFrame, target: int) -> list[gpd.GeoDataFrame]:
    """Split parcels into spatially COMPACT chunks via a coarse grid.

    Chunking by row order (or even by Morton/Z-order, which jumps across
    quadrant boundaries) gives chunks scattered over the whole region, so Earth
    Engine ends up computing Sentinel-1 over the entire region for every single
    chunk - that is what made the first attempts so expensive. Binning by grid
    cell bounds every chunk to one cell (~18 km across for a 3,000 target),
    which is what keeps each export task cheap.
    """
    x = points.geometry.x.to_numpy()
    y = points.geometry.y.to_numpy()
    n = len(points)
    side = max(1, int(np.ceil(np.sqrt(np.ceil(n / target)))))
    xi = np.clip(((x - x.min()) / (np.ptp(x) + 1e-9) * side).astype(int), 0, side - 1)
    yi = np.clip(((y - y.min()) / (np.ptp(y) + 1e-9) * side).astype(int), 0, side - 1)
    cell = yi * side + xi

    order = np.argsort(cell, kind="stable")
    cells = cell[order]
    chunks, start = [], 0
    for i in range(1, len(cells) + 1):
        if i == len(cells) or cells[i] != cells[start]:
            group = order[start:i]
            for k in range(0, len(group), target):  # split an over-full cell
                chunks.append(points.iloc[group[k : k + target]])
            start = i
    return chunks


def parcel_centroids(region: str, data_root: str) -> gpd.GeoDataFrame:
    """BreizhCrops parcel centroids for ``region`` as EPSG:4326 points."""
    gdf = BreizhCrops(region=region, root=data_root).geodataframe()
    gdf = gdf.set_geometry("geometry")
    if gdf.crs is None:
        gdf = gdf.set_crs(2154)  # Lambert-93, the BreizhCrops shapefile CRS
    cent = gdf.geometry.centroid  # centroid in the projected CRS, then to lat/lon
    return gpd.GeoDataFrame(
        {"id": gdf["id"].astype("int64").values},
        geometry=cent.values,
        crs=2154,
    ).to_crs(4326)


def to_feature_collection(points: gpd.GeoDataFrame) -> ee.FeatureCollection:
    feats = [
        ee.Feature(ee.Geometry.Point([geom.x, geom.y]), {"id": int(pid)})
        for pid, geom in zip(points["id"], points.geometry)
    ]
    return ee.FeatureCollection(feats)


def s1_collection(aoi: ee.Geometry, orbit_pass: str) -> ee.ImageCollection:
    coll = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(aoi)
        .filterDate(S1_START, S1_END)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .select(["VV", "VH"])
    )
    if orbit_pass != "BOTH":
        coll = coll.filter(ee.Filter.eq("orbitProperties_pass", orbit_pass))
    return coll


def report_orbits(aoi: ee.Geometry) -> None:
    for p in ("ASCENDING", "DESCENDING"):
        n = s1_collection(aoi, p).size().getInfo()
        print(f"  {p}: {n} images over the region in 2017")


def timeseries_table(
    fc: ee.FeatureCollection,
    coll: ee.ImageCollection,
    tile_scale: float,
    scale: float,
) -> ee.FeatureCollection:
    """Long-format `(id, date, VV, VH)` rows: one per (parcel, covering image)."""

    def per_image(img):
        date = img.date().format("YYYY-MM-dd")
        return img.reduceRegions(
            collection=fc,
            reducer=ee.Reducer.first(),
            scale=scale,
            tileScale=tile_scale,
        ).map(lambda f: f.set("date", date))

    return coll.map(per_image).flatten().filter(ee.Filter.notNull(["VV", "VH"]))


def chunk_aoi(chunk: gpd.GeoDataFrame) -> ee.Geometry:
    return ee.Geometry.Rectangle(list(chunk.total_bounds)).buffer(2000)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", required=True,
                        choices=["frh01", "frh02", "frh03", "frh04"])
    parser.add_argument("--project", required=True, help="Earth Engine project id")
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--drive-folder", default="s1_export")
    parser.add_argument("--chunk-size", type=int, default=3000)
    parser.add_argument("--start-chunk", type=int, default=0)
    parser.add_argument("--max-chunks", type=int, default=0, metavar="N",
                        help="Launch at most N chunks. Use --max-chunks 1 first to "
                        "measure real EECU cost before committing the whole region.")
    parser.add_argument("--tile-scale", type=float, default=1,
                        help="reduceRegions tileScale. >1 uses SMALLER tiles: it "
                        "avoids out-of-memory but multiplies tiling overhead, so "
                        "keep it at 1 unless a chunk actually fails.")
    parser.add_argument("--scale", type=float, default=20,
                        help="Sampling scale in metres. S1 GRD is 10 m native, but "
                        "parcels are far larger than 20-30 m, so a coarser scale "
                        "reads far fewer pixels for essentially the same value.")
    parser.add_argument("--subsample", type=int, default=0, metavar="N",
                        help="Randomly keep only N parcels of the region (seed 42). "
                        "Cost scales with parcel count; a stratified subsample still "
                        "trains and evaluates a valid model.")
    parser.add_argument("--orbit", default="ASCENDING",
                        choices=["ASCENDING", "DESCENDING", "BOTH"],
                        help="Keep one orbit pass consistent across ALL regions.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Only report parcel count and per-orbit image count.")
    parser.add_argument("--no-wait", action="store_true",
                        help="Submit the tasks and exit immediately instead of "
                        "polling. Use when queueing several regions in one cell.")
    parser.add_argument("--test", type=int, metavar="N", default=0,
                        help="Synchronously sample the first N sorted parcels and "
                        "print real rows. Costs almost nothing. Do this first.")
    args = parser.parse_args()

    ee.Initialize(project=args.project)

    print(f"[{args.region}] loading parcel centroids ...")
    points = parcel_centroids(args.region, args.data_root)
    if args.subsample and args.subsample < len(points):
        points = points.sample(n=args.subsample, random_state=42).reset_index(drop=True)
        print(f"[{args.region}] subsampled to {len(points):,} parcels (seed 42)")
    n = len(points)
    aoi = ee.Geometry.Rectangle(list(points.total_bounds))
    print(f"[{args.region}] {n:,} parcels; bbox {list(points.total_bounds)}")
    report_orbits(aoi)

    if args.dry_run:
        return

    chunks = grid_chunks(points, args.chunk_size)
    spans = [max(np.ptp(c.geometry.x) * 74, np.ptp(c.geometry.y) * 111) for c in chunks]
    print(f"[{args.region}] {len(chunks)} grid chunks "
          f"(<= {args.chunk_size} parcels, <= {max(spans):.0f} km across)")

    if args.test:
        head = chunks[0].iloc[: args.test]
        table = timeseries_table(
            to_feature_collection(head),
            s1_collection(chunk_aoi(head), args.orbit),
            args.tile_scale,
            args.scale,
        )
        rows = table.limit(25).getInfo()["features"]
        total = table.size().getInfo()
        print(f"\n--- {len(rows)} of {total} rows for {len(head)} parcels "
              f"({total / max(len(head), 1):.1f} observations per parcel) ---")
        for r in rows:
            p = r["properties"]
            print(f"  id={p['id']}  {p['date']}  "
                  f"VV={p['VV']:.2f}  VH={p['VH']:.2f}")
        print("\nSane values look like VV -6..-16 dB and VH a few dB lower.")
        print("If so, rerun without --test to launch the real export.")
        return

    last = len(chunks)
    if args.max_chunks:
        last = min(last, args.start_chunk + args.max_chunks)
    print(f"[{args.region}] orbit={args.orbit}; launching chunks "
          f"{args.start_chunk}..{last - 1} of {len(chunks)}")

    tasks = []
    for c in range(args.start_chunk, last):
        chunk = chunks[c]
        table = timeseries_table(
            to_feature_collection(chunk),
            s1_collection(chunk_aoi(chunk), args.orbit),
            args.tile_scale,
            args.scale,
        )
        desc = f"s1_{args.region}_{c:03d}"
        task = ee.batch.Export.table.toDrive(
            collection=table,
            description=desc,
            folder=args.drive_folder,
            fileNamePrefix=desc,
            fileFormat="CSV",
            selectors=["id", "date", "VV", "VH"],
        )
        task.start()
        tasks.append((desc, task))
        print(f"  started {desc}  ({len(chunk):,} parcels)")

    print(f"\n[{args.region}] {len(tasks)} export tasks queued. Safe to disconnect "
          "now - they run server-side.")
    if args.no_wait:
        return
    print("Polling (Ctrl-C to stop):")
    try:
        while True:
            states = [t.status().get("state") for _, t in tasks]
            done = sum(s in ("COMPLETED", "FAILED", "CANCELLED") for s in states)
            print(f"  {done}/{len(tasks)} finished "
                  f"({states.count('COMPLETED')} completed, "
                  f"{states.count('FAILED')} failed)")
            if done == len(tasks):
                break
            time.sleep(60)
    except KeyboardInterrupt:
        print("Stopped polling; tasks continue in Earth Engine.")

    for desc, t in tasks:
        st = t.status()
        if st.get("state") == "FAILED":
            print(f"  FAILED {desc}: {st.get('error_message')}")


if __name__ == "__main__":
    main()
