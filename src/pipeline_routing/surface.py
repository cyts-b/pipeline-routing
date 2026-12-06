"""Construction of geographical cost surfaces from raster and vector layers.

The cost multiplier of a cell is

    c = base * prod_k m_k^[cell touched by layer k] * f_slope

following Yeates et al. (2024), Table 4 and the original preprocessing:

* ``base``: a base raster transformed by ``base ** base_exponent`` (population class
  squared by default: classes 1-6 give 1, 4, ..., 36; the unpopulated class -1 gives 1).
  Cells where the base raster is NoData lie outside the valid domain.
* layer multipliers (defaults): existing pipelines 0.25, roads 3, railways 3, rivers 10,
  lakes 10, protected areas 10, national parks 30. Overlapping layers multiply
  cumulatively. Several source layers can form one mask (for example rivers from several
  datasets); a cell touched by any of them is multiplied once.
* slope factor in ``[factor_min, factor_max]`` (default 1-20), see :func:`slope_factor`.

Vector layers are rasterised onto the base grid with ``all_touched=True`` by default: every
cell touched by a line or polygon is affected (lines therefore form connected 8-neighbour
barriers or corridors). With ``all_touched=False`` only cells whose centre lies inside a
polygon (or on a line's rendered path) are affected.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from affine import Affine
from pyproj import CRS

from .raster import CostRaster

EUDEM_DN_FLAT = 250.0
"""EU-DEM v1.0 slope encoding: slope_degrees = arccos(DN / 250); DN 250 is flat."""


def slope_degrees_from_dn(dn: np.ndarray, dn_flat: float = EUDEM_DN_FLAT) -> np.ndarray:
    """Slope angle (degrees) from EU-DEM slope digital numbers, ``arccos(DN / dn_flat)``.

    Values outside ``[0, dn_flat]`` give NaN.
    """
    d = np.asarray(dn, dtype=float)
    out = np.degrees(np.arccos(np.clip(d / dn_flat, 0.0, 1.0)))
    return np.where((d >= 0) & (d <= dn_flat), out, np.nan)


@dataclass
class SlopeConfig:
    """Slope factor transformation.

    Attributes:
        method: ``"relative_dn"`` or ``"fixed_angle"``.

            * ``relative_dn`` (original preprocessing): linear in the digital number,
              ``f = fmin + (fmax - fmin) * (DN_ref_max - DN) / (DN_ref_max - DN_ref_min)``.
              Without reference values, the minimum and maximum DN of the valid cells of
              the domain are used, so the factor is relative to the region.
            * ``fixed_angle``: linear in the physical slope angle over a fixed range,
              ``f = fmin + (fmax - fmin) * slope_degrees / angle_max``.
        factor_min, factor_max: Factor range.
        dn_flat: DN of a flat surface (EU-DEM: 250, slope = arccos(DN / dn_flat)).
        nodata_values: DN values treated as NoData (EU-DEM fill value 0). NoData and
            values above ``dn_flat`` are excluded from normalisation.
        reference_dn_min, reference_dn_max: Optional fixed normalisation range for
            ``relative_dn`` (for consistent factors across regions). DN outside the range
            are clipped to the factor range and counted.
        angle_max: Upper angle of the fixed angular scale (degrees).
        missing: Handling of domain cells without valid slope: ``"invalid"`` (cell
            becomes invalid) or ``"factor_min"``.
    """

    method: str = "relative_dn"
    factor_min: float = 1.0
    factor_max: float = 20.0
    dn_flat: float = EUDEM_DN_FLAT
    nodata_values: tuple[float, ...] = (0.0,)
    reference_dn_min: float | None = None
    reference_dn_max: float | None = None
    angle_max: float = 90.0
    missing: str = "invalid"

    def __post_init__(self) -> None:
        if self.method not in ("relative_dn", "fixed_angle"):
            raise ValueError("slope method must be 'relative_dn' or 'fixed_angle'")
        if not (0 < self.factor_min <= self.factor_max):
            raise ValueError("require 0 < factor_min <= factor_max")
        if self.missing not in ("invalid", "factor_min"):
            raise ValueError("missing must be 'invalid' or 'factor_min'")
        if (self.reference_dn_min is None) != (self.reference_dn_max is None):
            raise ValueError("give both reference_dn_min and reference_dn_max, or neither")
        if self.reference_dn_min is not None and not self.reference_dn_min < self.reference_dn_max:
            raise ValueError("reference_dn_min must be below reference_dn_max")
        if not (0 < self.angle_max <= 90):
            raise ValueError("angle_max must be in (0, 90]")
        self.nodata_values = tuple(float(v) for v in self.nodata_values)


def slope_factor(
    dn: np.ndarray, config: SlopeConfig | None = None, domain: np.ndarray | None = None
) -> tuple[np.ndarray, dict[str, Any]]:
    """Slope cost factor per cell and the normalisation metadata.

    Args:
        dn: Slope digital numbers.
        config: Transformation settings.
        domain: Optional mask of cells used for normalisation (default: all cells).

    Returns:
        ``(factor, metadata)``; factor is NaN where the slope is missing.
    """
    cfg = config or SlopeConfig()
    d = np.asarray(dn, dtype=float)
    valid = np.isfinite(d) & (d >= 0) & (d <= cfg.dn_flat)
    for v in cfg.nodata_values:
        valid &= d != v
    sel = valid if domain is None else valid & domain
    fmin, fmax = cfg.factor_min, cfg.factor_max
    meta: dict[str, Any] = {
        "method": cfg.method,
        "factor_min": fmin,
        "factor_max": fmax,
        "dn_flat": cfg.dn_flat,
        "nodata_values": list(cfg.nodata_values),
        "valid_cells": int(sel.sum()),
    }
    f = np.full(d.shape, np.nan)
    if cfg.method == "relative_dn":
        if cfg.reference_dn_min is not None:
            lo, hi = float(cfg.reference_dn_min), float(cfg.reference_dn_max)
            meta["normalisation"] = "reference"
        else:
            if not sel.any():
                raise ValueError("no valid slope cells for normalisation")
            lo, hi = float(d[sel].min()), float(d[sel].max())
            meta["normalisation"] = "observed"
        meta.update(dn_min=lo, dn_max=hi)
        if hi == lo:
            # completely flat (constant) slope raster: no relative variation
            f[valid] = fmin
            meta["constant_slope"] = True
        else:
            x = (hi - d[valid]) / (hi - lo)
            xs = (hi - d[sel]) / (hi - lo)
            meta["clipped_cells"] = int(((xs < 0) | (xs > 1)).sum())
            f[valid] = fmin + (fmax - fmin) * np.clip(x, 0.0, 1.0)
            meta["constant_slope"] = False
    else:
        ang = slope_degrees_from_dn(d[valid], cfg.dn_flat)
        meta["angle_max"] = cfg.angle_max
        meta["clipped_cells"] = int(
            (slope_degrees_from_dn(d[sel], cfg.dn_flat) > cfg.angle_max).sum()
        )
        f[valid] = fmin + (fmax - fmin) * np.clip(ang / cfg.angle_max, 0.0, 1.0)
        if sel.any():
            a_sel = slope_degrees_from_dn(d[sel], cfg.dn_flat)
            meta.update(
                angle_observed_min=float(a_sel.min()), angle_observed_max=float(a_sel.max())
            )
    if sel.any():
        fs = f[sel]
        meta.update(factor_observed_min=float(fs.min()), factor_observed_max=float(fs.max()))
    return f, meta


@dataclass
class LayerSpec:
    """A multiplier layer: rasterised vector features or a mask raster on the grid.

    Attributes:
        name: Label.
        sources: Layer names in the vector dataset (merged into one mask). Empty for a
            raster layer.
        multiplier: Cost multiplier for touched cells.
        filters: Conditions ``{"column", "op", "value"}`` combined with AND. ``op`` is one
            of ``==, !=, in, not_in, >, >=, <, <=``; comparisons coerce the column to
            numbers (non-numeric values fail the condition).
        all_touched: Rasterisation rule (see module docstring).
        simplify: Optional simplification tolerance in the source CRS units.
        raster: Optional path of a mask raster aligned with the base grid, used instead of
            vector sources: cells with a finite value > 0 belong to the layer. Useful for
            masks rasterised once from detailed geometries.
    """

    name: str
    sources: list[str] = field(default_factory=list)
    multiplier: float = 1.0
    filters: list[dict[str, Any]] = field(default_factory=list)
    all_touched: bool = True
    simplify: float | None = None
    raster: str | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.multiplier) and self.multiplier > 0):
            raise ValueError(f"layer {self.name!r}: multiplier must be positive")
        if isinstance(self.sources, str):
            self.sources = [self.sources]
        if self.raster is not None and (self.sources or self.filters or self.simplify):
            raise ValueError(
                f"layer {self.name!r}: a raster layer takes no sources, filters or simplify"
            )
        if self.raster is None and not self.sources:
            raise ValueError(f"layer {self.name!r}: needs vector sources or a raster")


def _apply_filters(gdf, filters: list[dict[str, Any]]):
    import pandas as pd

    m = np.ones(len(gdf), dtype=bool)
    for f in filters:
        col, op, val = f["column"], f["op"], f.get("value")
        if col not in gdf.columns:
            raise ValueError(f"filter column {col!r} not in layer")
        s = gdf[col]
        if op in (">", ">=", "<", "<="):
            x = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
            with np.errstate(invalid="ignore"):
                r = {">": x > val, ">=": x >= val, "<": x < val, "<=": x <= val}[op]
            m &= np.nan_to_num(r, nan=0).astype(bool)
        elif op == "==":
            m &= (s == val).to_numpy() | (pd.to_numeric(s, errors="coerce") == val).to_numpy()
        elif op == "!=":
            m &= ~((s == val).to_numpy() | (pd.to_numeric(s, errors="coerce") == val).to_numpy())
        elif op == "in":
            m &= s.isin(val).to_numpy()
        elif op == "not_in":
            m &= ~s.isin(val).to_numpy()
        else:
            raise ValueError(f"unknown filter operator {op!r}")
    return gdf[m]


@dataclass
class CostSurface:
    """A constructed cost raster and its construction metadata."""

    raster: CostRaster
    metadata: dict[str, Any]


def rasterise_layer(
    gdf, transform: Affine, shape: tuple[int, int], crs: CRS, all_touched: bool = True
) -> np.ndarray:
    """Boolean mask of cells touched by the geometries (reprojected to ``crs``)."""
    from rasterio.features import rasterize

    if len(gdf) == 0:
        return np.zeros(shape, dtype=bool)
    g = gdf.to_crs(crs)
    geoms = [x for x in g.geometry if x is not None and not x.is_empty]
    if not geoms:
        return np.zeros(shape, dtype=bool)
    return rasterize(
        ((x, 1) for x in geoms),
        out_shape=shape,
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=all_touched,
    ).astype(bool)


def build_cost_surface(
    base: np.ndarray,
    transform: Affine,
    crs: CRS | str,
    layers: list[tuple[LayerSpec, Any]] | None = None,
    slope_dn: np.ndarray | None = None,
    slope: SlopeConfig | None = None,
    base_exponent: float = 2.0,
    base_nodata: float | None = None,
) -> CostSurface:
    """Combine a base raster, multiplier layers and slope into a cost surface.

    Args:
        base: Base raster on the target grid (for example population classes).
        transform, crs: Georeferencing of the target grid (projected CRS).
        layers: Pairs ``(LayerSpec, data)``: a GeoDataFrame with the merged source
            features of the layer (any CRS), or an array on the target grid whose cells
            with a finite value > 0 form the layer mask.
        slope_dn: Optional slope digital numbers on the target grid.
        slope: Slope factor settings.
        base_exponent: Exponent applied to the base values.
        base_nodata: NoData value of the base raster (non-finite values are always NoData).
    """
    crs = CRS.from_user_input(crs)
    b = np.asarray(base, dtype=float)
    shape = b.shape
    domain = np.isfinite(b)
    if base_nodata is not None:
        domain &= b != base_nodata
    c = np.full(shape, np.nan)
    c[domain] = np.power(b[domain], base_exponent)
    domain &= np.isfinite(c) & (c > 0)
    meta: dict[str, Any] = {
        "grid": {"crs": crs.to_string(), "transform": list(transform)[:6], "shape": list(shape)},
        "base": {
            "exponent": base_exponent,
            "nodata": base_nodata,
            "domain_cells": int(domain.sum()),
            "values": {
                str(k): int(v)
                for k, v in zip(*np.unique(b[domain], return_counts=True), strict=True)
            },
        },
        "layers": [],
        "overlap_rule": "multipliers of overlapping layers multiply cumulatively",
    }
    for spec, data in layers or []:
        if isinstance(data, np.ndarray):
            if data.shape != shape:
                raise ValueError(f"layer {spec.name!r}: mask shape {data.shape} != {shape}")
            with np.errstate(invalid="ignore"):
                mask = np.isfinite(data) & (data > 0)
            n = None
        else:
            g = _apply_filters(data, spec.filters) if spec.filters else data
            n = len(g)
            if spec.simplify:
                g = g.copy()
                g["geometry"] = (
                    g.geometry.simplify(spec.simplify).buffer(0)
                    if g.geom_type.str.contains("Polygon").any()
                    else g.geometry.simplify(spec.simplify)
                )
            mask = rasterise_layer(g, transform, shape, crs, spec.all_touched)
        c[mask & domain] *= spec.multiplier
        meta["layers"].append(
            {**asdict(spec), "features": n, "cells_touched_in_domain": int((mask & domain).sum())}
        )
    if slope_dn is not None:
        f, smeta = slope_factor(slope_dn, slope, domain)
        missing = domain & ~np.isfinite(f)
        cfg = slope or SlopeConfig()
        smeta["domain_cells_without_slope"] = int(missing.sum())
        if cfg.missing == "factor_min":
            f = np.where(missing, cfg.factor_min, f)
        else:
            domain &= ~missing
        c = np.where(domain, c * f, np.nan)
        meta["slope"] = smeta
    c[~domain] = np.nan
    meta["valid_cells"] = int(domain.sum())
    v = c[domain]
    if v.size:
        meta["value_summary"] = {
            q: float(np.quantile(v, p))
            for q, p in (
                ("min", 0),
                ("p25", 0.25),
                ("median", 0.5),
                ("p75", 0.75),
                ("p99", 0.99),
                ("max", 1),
            )
        }
    return CostSurface(CostRaster(c, transform, crs), meta)


def save_cost_surface(surface: CostSurface, path: str | Path) -> None:
    """Write the cost raster (GeoTIFF) and its metadata (``<name>.json``)."""
    import json

    from .raster import save_cost_raster

    path = Path(path)
    save_cost_raster(surface.raster, path)
    path.with_suffix(".json").write_text(json.dumps(surface.metadata, indent=1, default=str))


def build_cost_surface_from_config(table: dict[str, Any], base_dir: str | Path) -> CostSurface:
    """Build a cost surface from a ``[surface]`` configuration table.

    Keys: ``base`` (raster path), ``base_exponent``, ``vector`` (vector dataset path),
    ``slope_dn`` (optional raster path), ``[surface.slope]`` (:class:`SlopeConfig` fields)
    and ``[[surface.layers]]`` (:class:`LayerSpec` fields; vector layers need ``vector``,
    raster layers give ``raster``). Paths are relative to
    ``base_dir``. All rasters must share the base grid.
    """
    import geopandas as gpd
    import pandas as pd
    import rasterio

    base_dir = Path(base_dir)
    known = {"base", "base_exponent", "vector", "slope_dn", "slope", "layers"}
    unknown = set(table) - known
    if unknown:
        raise ValueError(f"unknown key(s) in [surface]: {', '.join(sorted(unknown))}")
    with rasterio.open(base_dir / table["base"]) as ds:
        base = ds.read(1).astype(float)
        if ds.nodata is not None:
            base[base == ds.nodata] = np.nan
        transform, crs, shape = ds.transform, CRS.from_user_input(ds.crs), (ds.height, ds.width)
    dn = None
    if table.get("slope_dn"):
        with rasterio.open(base_dir / table["slope_dn"]) as ds:
            if (ds.transform, (ds.height, ds.width)) != (transform, shape) or CRS.from_user_input(
                ds.crs
            ) != crs:
                raise ValueError("slope raster is not aligned with the base raster")
            dn = ds.read(1).astype(float)
    layers: list[tuple[LayerSpec, Any]] = []
    for spec_d in table.get("layers", []):
        spec = LayerSpec(**spec_d)
        if spec.raster is not None:
            with rasterio.open(base_dir / spec.raster) as ds:
                if (ds.transform, (ds.height, ds.width)) != (
                    transform,
                    shape,
                ) or CRS.from_user_input(ds.crs) != crs:
                    raise ValueError(f"layer {spec.name!r}: raster is not aligned with the base")
                m = ds.read(1).astype(float)
                if ds.nodata is not None:
                    m[m == ds.nodata] = np.nan
            layers.append((spec, m))
            continue
        parts = [
            gpd.read_file(base_dir / table["vector"], layer=s).to_crs(crs)
            if not spec.simplify
            else gpd.read_file(base_dir / table["vector"], layer=s)
            for s in spec.sources
        ]
        if spec.simplify:
            parts = [p.to_crs(parts[0].crs) for p in parts]
        layers.append(
            (spec, gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs))
        )
    slope = SlopeConfig(
        **{k: (tuple(v) if k == "nodata_values" else v) for k, v in table.get("slope", {}).items()}
    )
    s = build_cost_surface(base, transform, crs, layers, dn, slope, table.get("base_exponent", 2.0))
    s.metadata["inputs"] = {k: table[k] for k in ("base", "vector", "slope_dn") if k in table}
    return s
