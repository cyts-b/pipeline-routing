"""Prepare the clipped geographical datasets of the German demonstration.

This script documents how ``case_studies/germany/data`` was produced from the original
third-party datasets. It is not needed to run the demonstration. Every input path is a
command-line argument; nothing is downloaded.

Outputs (written to ``--out``):

* ``population_class_600m.tif``  Zensus 2011 population class per 600 m cell (int8,
  classes -1 and 1-6, NoData -128 outside the census coverage); centre-point
  rasterisation of the 1 km census polygons onto the routing grid.
* ``slope_dn_600m.tif``  EU-DEM v1.0 slope digital numbers (uint8, DN = 250 cos(slope),
  0 = NoData/fill), nearest-neighbour resampling of the 25 m tiles onto the routing grid.
* ``layers.gpkg``  vector layers clipped to the routing grid extent plus a margin, in
  their source coordinate reference systems with all source attributes.
* ``protected_areas_600m.tif``, ``national_parks_600m.tif``  masks (uint8, 1 = touched)
  of nationally designated areas (CDDA) other than national parks and of national parks,
  rasterised onto the routing grid from the unsimplified polygons (all cells touched).
  The masks are exact for the routing grid, whereas the full-detail polygons (about
  15 million vertices) are not needed by the demonstration.
* ``construction_raster_reference.tif``  the construction cost raster of the original study
  (EPSG:31468, 600 m), losslessly recompressed and unchanged in value and georeferencing.
* ``emitters_cement_lime.csv``, ``sinks.csv``  demonstration emitters (cement clinker and
  lime installations) and destinations.
* ``preparation_log.json``  inputs, checksums, processing steps and feature counts.

Routing grid: EPSG:31468 (DHDN / 3-degree Gauss-Krueger zone 4), 600 m cells, north-up,
x 4 069 800-4 713 000 m, y 5 238 000-6 109 800 m (1072 x 1453 cells). The cell edges coincide
with those of the original construction raster.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.warp import reproject, transform_bounds
from shapely.geometry import box

GRID_CRS = "EPSG:31468"
GRID_TRANSFORM = Affine(600.0, 0.0, 4_069_800.0, 0.0, -600.0, 6_109_800.0)
GRID_SHAPE = (1453, 1072)
MARGIN_M = 20_000.0

NE_LAYERS = {
    "ne_rivers_europe": "ne_10m_rivers_europe.shp",
    "ne_rivers_lake_centerlines": "ne_10m_rivers_lake_centerlines.shp",
    "ne_lakes_europe": "ne_10m_lakes_europe.shp",
    "ne_lakes": "ne_10m_lakes.shp",
    "ne_roads": "ne_10m_roads.shp",
    "ne_railroads": "ne_10m_railroads.shp",
    "ne_countries": "ne_10m_admin_0_countries.shp",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def grid_bounds(margin: float = 0.0) -> tuple[float, float, float, float]:
    h, w = GRID_SHAPE
    t = GRID_TRANSFORM
    return (t.c - margin, t.f + h * t.e - margin, t.c + w * t.a + margin, t.f + margin)


def clip_vector(path: Path, log: dict, name: str) -> gpd.GeoDataFrame:
    """Read features intersecting the grid extent (+ margin) and clip them to it."""
    with rasterio.Env():
        crs = gpd.read_file(path, rows=1).crs
    bb = transform_bounds(GRID_CRS, crs, *grid_bounds(MARGIN_M), densify_pts=50)
    gdf = gpd.read_file(path, bbox=bb, engine="pyogrio")
    n_read = len(gdf)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    gdf["geometry"] = gdf.geometry.make_valid()
    gdf = gdf.clip(box(*bb))
    gdf = gdf[~gdf.geometry.is_empty]
    log["layers"][name] = {
        "source": str(path.name),
        "source_sha256": sha256(path),
        "crs": crs.to_string(),
        "features_in_bbox": n_read,
        "features_written": len(gdf),
        "clip_bounds_source_crs": list(bb),
    }
    return gdf


def _mask(gdf: gpd.GeoDataFrame, chunk: int = 500) -> np.ndarray:
    """all_touched mask on the routing grid, rasterised in chunks to bound memory."""
    out = np.zeros(GRID_SHAPE, dtype=bool)
    for k in range(0, len(gdf), chunk):
        g = gdf.iloc[k : k + chunk].to_crs(GRID_CRS)
        out |= rasterize(
            ((geom, 1) for geom in g.geometry),
            out_shape=GRID_SHAPE,
            transform=GRID_TRANSFORM,
            fill=0,
            dtype="uint8",
            all_touched=True,
        ).astype(bool)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--census", type=Path, required=True, help="Population.shp (Zensus 2011 classes)"
    )
    ap.add_argument("--kunz-dir", type=Path, required=True, help="folder with pipelines.shp")
    ap.add_argument("--natural-earth-dir", type=Path, required=True)
    ap.add_argument("--cdda", type=Path, required=True, help="cdda_v15.shp")
    ap.add_argument("--wise", type=Path, required=True, help="Transitional_waters.shp")
    ap.add_argument("--slope-tiles", type=Path, nargs="+", required=True)
    ap.add_argument("--reference-raster", type=Path, required=True)
    ap.add_argument("--emitters", type=Path, required=True)
    ap.add_argument("--sinks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    log: dict = {
        "grid": {
            "crs": GRID_CRS,
            "transform": list(GRID_TRANSFORM)[:6],
            "shape": list(GRID_SHAPE),
            "vector_clip_margin_m": MARGIN_M,
        },
        "layers": {},
        "rasters": {},
    }
    h, w = GRID_SHAPE
    tif = dict(
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        crs=GRID_CRS,
        transform=GRID_TRANSFORM,
        compress="deflate",
        zlevel=9,
        tiled=True,
        blockxsize=256,
        blockysize=256,
    )

    # population classes
    pop = gpd.read_file(a.census)
    src_crs = pop.crs.to_string()
    pop["EINW"] = pd.to_numeric(pop["EINW"], downcast="integer")
    classes = sorted(pop["EINW"].unique().tolist())
    popg = pop.to_crs(GRID_CRS)
    arr = rasterize(
        ((g, int(v)) for g, v in zip(popg.geometry, popg["EINW"], strict=True)),
        out_shape=GRID_SHAPE,
        transform=GRID_TRANSFORM,
        fill=-128,
        dtype="int16",
        all_touched=False,
    ).astype(np.int8)
    p = out / "population_class_600m.tif"
    with rasterio.open(p, "w", dtype="int8", nodata=-128, **tif) as ds:
        ds.write(arr, 1)
    log["rasters"]["population_class_600m.tif"] = {
        "source": a.census.name,
        "source_sha256": sha256(a.census),
        "source_crs": src_crs,
        "source_features": len(pop),
        "source_classes": classes,
        "method": "reprojected polygons, centre-point rasterisation (all_touched=False)",
        "cells_with_class": {int(c): int((arr == c).sum()) for c in classes},
        "cells_nodata": int((arr == -128).sum()),
    }

    # slope DN
    dn = np.zeros(GRID_SHAPE, dtype=np.uint8)
    tiles = []
    for tp in a.slope_tiles:
        tmp = np.zeros(GRID_SHAPE, dtype=np.uint8)
        with rasterio.open(tp) as src:
            reproject(
                rasterio.band(src, 1),
                tmp,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=0,
                dst_transform=GRID_TRANSFORM,
                dst_crs=GRID_CRS,
                dst_nodata=0,
                resampling=Resampling.nearest,
            )
            tiles.append(
                {
                    "file": tp.name,
                    "bytes": tp.stat().st_size,
                    "crs": src.crs.to_string(),
                    "resolution_m": list(src.res),
                    "bounds": list(src.bounds),
                }
            )
        fill = (dn == 0) & (tmp != 0)
        dn[fill] = tmp[fill]
    p = out / "slope_dn_600m.tif"
    with rasterio.open(p, "w", dtype="uint8", nodata=0, **tif) as ds:
        ds.write(dn, 1)
    inside = arr != -128
    log["rasters"]["slope_dn_600m.tif"] = {
        "source_tiles": tiles,
        "method": "nearest-neighbour resampling of DN onto the routing grid; DN 0 = NoData/fill",
        "dn_encoding": "slope_degrees = arccos(DN / 250) (EU-DEM slope DN conversion table)",
        "dn_range_inside_census": [
            int(dn[inside & (dn > 0)].min()),
            int(dn[inside & (dn > 0)].max()),
        ],
        "dn_zero_inside_census": int((inside & (dn == 0)).sum()),
    }

    # vectors
    gpkg = out / "layers.gpkg"
    if gpkg.exists():
        gpkg.unlink()
    layers = {
        "pipelines": a.kunz_dir / "pipelines.shp",
        "transitional_waters": a.wise,
        **{k: a.natural_earth_dir / v for k, v in NE_LAYERS.items()},
    }
    for name, path in layers.items():
        gdf = clip_vector(path, log, name)
        gdf.to_file(gpkg, layer=name, driver="GPKG", engine="pyogrio")

    # protected areas: masks from the unsimplified polygons
    cdda = clip_vector(a.cdda, log, "protected_areas")
    del log["layers"]["protected_areas"]
    import shapely

    rec = {
        "source": a.cdda.name,
        "source_sha256": sha256(a.cdda),
        "source_crs": str(cdda.crs),
        "features": len(cdda),
        "vertices": int(shapely.get_num_coordinates(cdda.geometry.values).sum()),
        "method": "unsimplified polygons (make_valid), all_touched rasterisation onto the grid",
        "designation_column": "DESIGNATE",
    }
    for fname, sel in (
        ("protected_areas_600m.tif", cdda["DESIGNATE"] != "National Park"),
        ("national_parks_600m.tif", cdda["DESIGNATE"] == "National Park"),
    ):
        m = _mask(cdda[sel])
        with rasterio.open(out / fname, "w", dtype="uint8", nodata=None, **tif) as ds:
            ds.write(m.astype("uint8"), 1)
        log["rasters"][fname] = {
            **rec,
            "selection": "DESIGNATE != 'National Park'"
            if fname.startswith("protected")
            else "DESIGNATE == 'National Park'",
            "selected_features": int(sel.sum()),
            "cells": int(m.sum()),
        }
    del cdda

    # reference raster (values and georeferencing unchanged)
    with rasterio.open(a.reference_raster) as src:
        v = src.read(1)
        prof = src.profile.copy()
        prof.update(
            compress="deflate",
            predictor=3,
            zlevel=9,
            tiled=True,
            blockxsize=256,
            blockysize=256,
            nodata=np.nan,
        )
        p = out / "construction_raster_reference.tif"
        with rasterio.open(p, "w", **prof) as ds:
            ds.write(v, 1)
    with rasterio.open(p) as chk:
        assert np.array_equal(chk.read(1), v, equal_nan=True)
    log["rasters"]["construction_raster_reference.tif"] = {
        "source": a.reference_raster.name,
        "source_sha256": sha256(a.reference_raster),
        "transform": list(prof["transform"])[:6],
        "shape": list(v.shape),
        "crs": str(prof["crs"]),
        "method": "lossless recompression (deflate, floating-point predictor); array identical",
    }

    # emitters and sinks
    em = pd.read_csv(a.emitters, dtype={"number": str, "postcode": str})
    if em["number"].duplicated().any() or em["em_mean"].isna().any():
        raise ValueError("emitter table: duplicate identifiers or missing emissions")
    em.to_csv(out / "emitters_cement_lime.csv", index=False)
    sk = pd.read_csv(a.sinks, dtype={"node_id": str})
    sk.to_csv(out / "sinks.csv", index=False)
    log["tables"] = {
        "emitters_cement_lime.csv": {
            "source_sha256": sha256(a.emitters),
            "rows": len(em),
            "total_em_mean_t_per_year": float(em["em_mean"].sum()),
            "by_activity": {
                k: {"rows": int(len(g)), "total_em_mean_t_per_year": float(g["em_mean"].sum())}
                for k, g in em.groupby("activity")
            },
            "location_basis_counts": em["location_basis"].value_counts().to_dict(),
        },
        "sinks.csv": {"source_sha256": sha256(a.sinks), "rows": len(sk)},
    }
    log["outputs"] = {
        f.name: {"bytes": f.stat().st_size, "sha256": sha256(f)}
        for f in sorted(out.iterdir())
        if f.name != "preparation_log.json"
    }
    (out / "preparation_log.json").write_text(json.dumps(log, indent=1, default=str))
    print(json.dumps({k: v["bytes"] for k, v in log["outputs"].items()}, indent=1))


if __name__ == "__main__":
    main()
