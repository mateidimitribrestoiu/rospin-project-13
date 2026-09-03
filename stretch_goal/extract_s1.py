"""Extract per-parcel Sentinel-1 GRD time series for the BreizhCrops parcels.

This builds the Sentinel-1 side of the S1/S2 ensemble. For each BreizhCrops
region it takes the parcel polygons (shipped with the dataset), reduces them to
centroids, and samples ``COPERNICUS/S1_GRD`` VV/VH backscatter (already sigma-0
in dB) at every 2017 acquisition day. Output is a WIDE CSV per chunk: one row
per parcel, one column per (day, polarisation) -

    id,20170103_VV,20170103_VH,20170109_VV,20170109_VH,...

Empty cells = the parcel was outside that day's swath. Phase 2 melts this into
per-parcel ``(s1_x[T,3], s1_doy[T])`` arrays keyed by the same parcel ``id``
that ``FusionDataset`` / the S1 source contract use.

Run it on Colab. Authenticate ONCE in a normal cell first:

    import ee
    ee.Authenticate()
    ee.Initialize(project="YOUR_PROJECT_ID")

then run this per region:

    !python stretch_goal/extract_s1.py --region frh03 --project YOUR_PROJECT_ID \
        --drive-folder s1_export

Exports land in Google Drive under ``--drive-folder``. Download that folder and
point Phase 2 at it. Re-running skips chunks whose task already succeeded is NOT
automatic - if a run dies, note which chunk indices finished and pass
``--start-chunk N``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import ee  # noqa: E402
import geopandas as gpd  # noqa: E402
from breizhcrops import BreizhCrops  # noqa: E402

S1_START = "2017-01-01"
S1_END = "2018-01-01"


def parcel_centroids(region: str, data_root: str) -> gpd.GeoDataFrame:
    """BreizhCrops parcel centroids for ``region`` as EPSG:4326 points."""
    gdf = BreizhCrops(region=region, root=data_root).geodataframe()
    gdf = gdf.set_geometry("geometry")
    if gdf.crs is None:
        gdf = gdf.set_crs(2154)  # Lambert-93, the BreizhCrops shapefile CRS
    gdf = gdf.to_crs(4326)
    # centroid in the projected CRS is more correct than in lat/lon
    cent = gdf.to_crs(2154).geometry.centroid.to_crs(4326)
    out = gpd.GeoDataFrame(
        {"id": gdf["id"].astype("int64").values}, geometry=cent.values, crs=4326
    )
    return out


def to_feature_collection(points: gpd.GeoDataFrame) -> ee.FeatureCollection:
    feats = [
        ee.Feature(
            ee.Geometry.Point([geom.x, geom.y]), {"id": int(pid)}
        )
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


def stacked_image(coll: ee.ImageCollection) -> ee.Image:
    """Collapse the S1 collection to ONE image, two bands per acquisition day:
    ``YYYYMMDD_VV`` and ``YYYYMMDD_VH``. Same-day passes (overlapping tracks) are
    mosaicked. Sampling one wide image per point avoids the out-of-memory blow-up
    of ``collection.map(sampleRegions).flatten()``.
    """
    days = ee.List(
        coll.aggregate_array("system:time_start")
        .map(lambda t: ee.Date(t).format("YYYYMMdd"))
        .distinct()
        .sort()
    )

    def per_day(d):
        d = ee.String(d)
        start = ee.Date.parse("YYYYMMdd", d)
        img = coll.filterDate(start, start.advance(1, "day")).mosaic()
        return img.select(["VV", "VH"]).rename([d.cat("_VV"), d.cat("_VH")])

    stacked = ee.ImageCollection(days.map(per_day)).toBands()
    # toBands() prefixes every band with "<index>_"; strip it back to YYYYMMDD_*
    names = stacked.bandNames()
    clean = names.map(lambda b: ee.String(b).replace("^[0-9]+_", ""))
    return stacked.rename(clean)


def sample_chunk(
    fc: ee.FeatureCollection, image: ee.Image, tile_scale: float
) -> ee.FeatureCollection:
    return image.sampleRegions(
        collection=fc,
        scale=10,
        projection="EPSG:4326",
        tileScale=tile_scale,
        geometries=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", required=True,
                        choices=["frh01", "frh02", "frh03", "frh04"])
    parser.add_argument("--project", required=True, help="Earth Engine project id")
    parser.add_argument("--data-root", default=str(PROJECT_ROOT / "data"))
    parser.add_argument("--drive-folder", default="s1_export")
    parser.add_argument("--chunk-size", type=int, default=8000)
    parser.add_argument("--start-chunk", type=int, default=0)
    parser.add_argument("--tile-scale", type=float, default=16,
                        help="sampleRegions tileScale; higher = less memory, slower.")
    parser.add_argument(
        "--orbit", default="ASCENDING",
        choices=["ASCENDING", "DESCENDING", "BOTH"],
        help="Keep one orbit pass consistent across ALL regions.",
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="Only report parcel count and per-orbit image count.")
    args = parser.parse_args()

    ee.Initialize(project=args.project)

    print(f"[{args.region}] loading parcel centroids ...")
    points = parcel_centroids(args.region, args.data_root)
    n = len(points)
    aoi = ee.Geometry.Rectangle(list(points.total_bounds))
    print(f"[{args.region}] {n:,} parcels; bbox {list(points.total_bounds)}")
    report_orbits(aoi)

    if args.dry_run:
        return

    n_chunks = (n + args.chunk_size - 1) // args.chunk_size
    print(f"[{args.region}] {n_chunks} chunks of up to {args.chunk_size}; "
          f"orbit={args.orbit}; starting at chunk {args.start_chunk}")

    tasks = []
    for c in range(args.start_chunk, n_chunks):
        lo, hi = c * args.chunk_size, min((c + 1) * args.chunk_size, n)
        chunk = points.iloc[lo:hi]
        fc = to_feature_collection(chunk)
        chunk_aoi = ee.Geometry.Rectangle(list(chunk.total_bounds)).buffer(1000)
        coll = s1_collection(chunk_aoi, args.orbit)
        image = stacked_image(coll)
        table = sample_chunk(fc, image, args.tile_scale)
        desc = f"s1_{args.region}_{c:03d}"
        task = ee.batch.Export.table.toDrive(
            collection=table,
            description=desc,
            folder=args.drive_folder,
            fileNamePrefix=desc,
            fileFormat="CSV",
        )
        task.start()
        tasks.append((desc, task))
        print(f"  started {desc}  (parcels {lo:,}-{hi:,})")

    print(f"\n[{args.region}] {len(tasks)} export tasks queued. Monitor with:")
    print("  import ee; ee.Initialize(project=...); "
          "[ (t['description'], t['state']) for t in ee.batch.Task.list()[:20] ]")
    print("Poll here (Ctrl-C to stop; tasks keep running server-side):")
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
