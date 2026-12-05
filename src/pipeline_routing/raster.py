"""Cost rasters and their sparse 8-neighbour routing graphs.

A cost raster holds a dimensionless traversal cost multiplier per cell (for example
population class squared times obstacle multipliers). Moving between two neighbouring
cells costs the mean of their multipliers times the physical step length in metres:

    w(i, j) = (c_i + c_j) / 2 * s_ij,

with ``s_ij`` the cell width or height for orthogonal steps and their hypotenuse for
diagonal steps. The accumulated routing weight of a path therefore has the unit
"multiplier x metre". It ranks routes; it is not a monetary construction cost. For square
cells it is proportional to the classic cell-unit weight (mean, x sqrt(2) on diagonals).

Cells that are NoData, non-finite or not strictly positive are invalid. By default they are
impassable (``invalid_cells="block"``); alternatively they can be traversed with an explicit
fallback multiplier (``invalid_cells="fallback"``). All eight neighbours are connected,
including at the raster boundary. A diagonal step between two valid cells is allowed even
if both cells beside it are invalid.

Rasters must be north-up or axis-flipped (no rotation or shear) and in a projected
coordinate reference system with linear units; geographic coordinates are rejected.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from affine import Affine
from pyproj import CRS
from scipy import sparse

# offsets (drow, dcol) of the four undirected neighbour directions
_OFFSETS = ((0, 1), (1, 0), (1, 1), (1, -1))


@dataclass
class CostRaster:
    """A cost multiplier grid with georeferencing.

    Attributes:
        values: 2-D array of cost multipliers (converted to float64).
        transform: Affine transform from (col, row) to (x, y) of the cell corner.
        crs: Projected coordinate reference system.
        nodata: Optional NoData value (cells equal to it are invalid).
    """

    values: np.ndarray
    transform: Affine
    crs: CRS
    nodata: float | None = None
    _unit: float = field(init=False, repr=False, default=1.0)

    def __post_init__(self) -> None:
        self.values = np.asarray(self.values, dtype=np.float64)
        if self.values.ndim != 2 or min(self.values.shape) < 1:
            raise ValueError("cost raster values must be a non-empty 2-D array")
        if not isinstance(self.transform, Affine):
            self.transform = Affine(*tuple(self.transform)[:6])
        t = self.transform
        if t.b != 0 or t.d != 0:
            raise ValueError("rotated or sheared raster transforms are not supported")
        if t.a == 0 or t.e == 0:
            raise ValueError("raster cell size must be non-zero")
        if self.crs is None:
            raise ValueError("a projected CRS is required for physical distances")
        self.crs = CRS.from_user_input(self.crs)
        if self.crs.is_geographic or not self.crs.is_projected:
            raise ValueError(
                f"CRS {self.crs.to_string()} is not projected; reproject the raster to a "
                "projected CRS with linear units (degrees are not metres)"
            )
        units = {ax.unit_name for ax in self.crs.axis_info[:2]}
        factors = {ax.unit_conversion_factor for ax in self.crs.axis_info[:2]}
        if len(factors) != 1:
            raise ValueError(f"CRS axes use different units: {units}")
        self._unit = float(factors.pop())

    # -------------------------------------------------------------- geometry
    @property
    def shape(self) -> tuple[int, int]:
        return self.values.shape  # type: ignore[return-value]

    @property
    def cell_width(self) -> float:
        """Physical cell width in metres."""
        return abs(self.transform.a) * self._unit

    @property
    def cell_height(self) -> float:
        """Physical cell height in metres."""
        return abs(self.transform.e) * self._unit

    @property
    def metres_per_unit(self) -> float:
        """Conversion factor from CRS units to metres."""
        return self._unit

    def valid_mask(self) -> np.ndarray:
        """Boolean mask of valid (finite, positive, not NoData) cells."""
        v = self.values
        m = np.isfinite(v) & (v > 0)
        if self.nodata is not None and np.isfinite(self.nodata):
            m &= v != self.nodata
        return m

    def cell_centres(self, rows, cols) -> tuple[np.ndarray, np.ndarray]:
        """Coordinates (CRS units) of cell centres."""
        rows = np.asarray(rows, dtype=float)
        cols = np.asarray(cols, dtype=float)
        t = self.transform
        return t.c + (cols + 0.5) * t.a, t.f + (rows + 0.5) * t.e

    def cell_index(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        """Row and column of the cells containing the points (may lie outside the grid)."""
        t = self.transform
        cols = np.floor((np.asarray(x, dtype=float) - t.c) / t.a).astype(np.int64)
        rows = np.floor((np.asarray(y, dtype=float) - t.f) / t.e).astype(np.int64)
        return rows, cols

    def bounds(self) -> tuple[float, float, float, float]:
        """(xmin, ymin, xmax, ymax) in CRS units."""
        h, w = self.shape
        t = self.transform
        xs = (t.c, t.c + w * t.a)
        ys = (t.f, t.f + h * t.e)
        return min(xs), min(ys), max(xs), max(ys)

    def step_lengths(self) -> dict[tuple[int, int], float]:
        """Physical step length (m) for each neighbour offset."""
        w, h = self.cell_width, self.cell_height
        d = math.hypot(w, h)
        return {(0, 1): w, (1, 0): h, (1, 1): d, (1, -1): d}


def load_cost_raster(path: str | Path, band: int = 1) -> CostRaster:
    """Read a single-band cost raster (any GDAL format) as :class:`CostRaster`."""
    import rasterio

    with rasterio.open(path) as ds:
        values = ds.read(band).astype(np.float64)
        nodata = ds.nodata
        if nodata is not None:
            values[values == nodata] = np.nan
        return CostRaster(values, ds.transform, CRS.from_user_input(ds.crs), None)


def save_cost_raster(raster: CostRaster, path: str | Path) -> None:
    """Write a cost raster as a losslessly compressed float64 GeoTIFF (NaN = invalid)."""
    import rasterio

    v = np.where(raster.valid_mask(), raster.values, np.nan)
    h, w = v.shape
    profile = dict(
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype="float64",
        crs=raster.crs.to_wkt(),
        transform=raster.transform,
        nodata=np.nan,
        compress="deflate",
        predictor=3,
        zlevel=9,
        tiled=True,
        blockxsize=256,
        blockysize=256,
    )
    if h < 256 or w < 256:
        profile.update(tiled=False)
        profile.pop("blockxsize")
        profile.pop("blockysize")
    with rasterio.open(path, "w", **profile) as ds:
        ds.write(v, 1)


@dataclass
class RasterGraph:
    """Sparse directed adjacency (both directions) of the raster cells.

    Node ``k`` is cell ``(k // width, k % width)``. ``matrix[i, j]`` is the routing weight
    of the step from cell ``i`` to cell ``j``.
    """

    raster: CostRaster
    matrix: sparse.csr_matrix
    passable: np.ndarray
    invalid_cells: str
    fallback_cost: float | None

    @property
    def width(self) -> int:
        return self.raster.shape[1]

    @property
    def n_edges(self) -> int:
        """Number of undirected edges."""
        return self.matrix.nnz // 2


def build_raster_graph(
    raster: CostRaster, invalid_cells: str = "block", fallback_cost: float = 100.0
) -> RasterGraph:
    """Construct the sparse 8-neighbour routing graph of a cost raster.

    Args:
        raster: The cost raster.
        invalid_cells: ``"block"`` (invalid cells are impassable) or ``"fallback"``.
        fallback_cost: Multiplier used for invalid cells under ``"fallback"``.
    """
    if invalid_cells not in ("block", "fallback"):
        raise ValueError("invalid_cells must be 'block' or 'fallback'")
    h, w = raster.shape
    valid = raster.valid_mask()
    if invalid_cells == "fallback":
        if not (math.isfinite(fallback_cost) and fallback_cost > 0):
            raise ValueError("fallback_cost must be positive")
        c = np.where(valid, raster.values, fallback_cost)
        passable = np.ones_like(valid)
    else:
        c = np.where(valid, raster.values, 0.0)
        passable = valid
    steps = raster.step_lengths()
    idx = np.arange(h * w, dtype=np.int64).reshape(h, w)
    rows, cols, data = [], [], []
    for dr, dc in _OFFSETS:
        r0, r1 = 0, h - dr
        c0, c1 = (0, w - dc) if dc >= 0 else (-dc, w)
        a = (slice(r0, r1), slice(c0, c1))
        b = (slice(r0 + dr, r1 + dr), slice(c0 + dc, c1 + dc))
        ok = passable[a] & passable[b]
        src = idx[a][ok]
        dst = idx[b][ok]
        wt = (c[a][ok] + c[b][ok]) * 0.5 * steps[(dr, dc)]
        rows += [src, dst]
        cols += [dst, src]
        data += [wt, wt]
    r = np.concatenate(rows).astype(np.int32 if h * w < 2**31 else np.int64)
    cc = np.concatenate(cols).astype(r.dtype)
    d = np.concatenate(data)
    m = sparse.csr_matrix((d, (r, cc)), shape=(h * w, h * w))
    m.sum_duplicates()
    return RasterGraph(
        raster, m, passable, invalid_cells, fallback_cost if invalid_cells == "fallback" else None
    )


@dataclass
class SnapResult:
    """Cells assigned to point locations."""

    rows: np.ndarray
    cols: np.ndarray
    distance: np.ndarray
    """Distance (m) from each point to the centre of its cell."""
    moved: np.ndarray
    """True where the containing cell was invalid or outside the grid."""


def snap_points(rgraph: RasterGraph, x, y, max_distance: float = math.inf) -> SnapResult:
    """Assign points (CRS coordinates) to passable cells.

    A point inside a passable cell is assigned to it. Otherwise it is snapped to the nearest
    passable cell centre (Euclidean, in metres). Points farther than ``max_distance`` from
    the centre of their assigned cell raise ``ValueError``.
    """
    from scipy.spatial import cKDTree

    r = rgraph.raster
    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = np.atleast_1d(np.asarray(y, dtype=float))
    rows, cols = r.cell_index(x, y)
    h, w = r.shape
    inside = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    ok = inside.copy()
    ok[inside] = rgraph.passable[rows[inside], cols[inside]]
    moved = ~ok
    if moved.any():
        vr, vc = np.nonzero(rgraph.passable)
        if vr.size == 0:
            raise ValueError("the raster has no passable cells")
        cx, cy = r.cell_centres(vr, vc)
        u = r.metres_per_unit
        tree = cKDTree(np.column_stack([cx * u, cy * u]))
        _, k = tree.query(np.column_stack([x[moved] * u, y[moved] * u]))
        rows[moved] = vr[k]
        cols[moved] = vc[k]
    cx, cy = r.cell_centres(rows, cols)
    dist = np.hypot(cx - x, cy - y) * r.metres_per_unit
    bad = dist > max_distance
    if bad.any():
        raise ValueError(
            f"{int(bad.sum())} point(s) are more than {max_distance} m from the nearest "
            f"passable cell (largest distance {dist.max():.0f} m): "
            f"indices {np.nonzero(bad)[0][:10].tolist()}"
        )
    return SnapResult(rows, cols, dist, moved)


def path_length(raster: CostRaster, cells: np.ndarray | list[int]) -> float:
    """Physical length (m) of a path given as consecutive flat cell indices."""
    cells = np.asarray(cells, dtype=np.int64)
    if cells.size < 2:
        return 0.0
    w = raster.shape[1]
    dr = np.abs(np.diff(cells // w))
    dc = np.abs(np.diff(cells % w))
    if np.any((dr > 1) | (dc > 1)) or np.any((dr == 0) & (dc == 0)):
        raise ValueError("cells are not a sequence of neighbouring cells")
    steps = np.where(
        (dr == 1) & (dc == 1),
        math.hypot(raster.cell_width, raster.cell_height),
        np.where(dr == 1, raster.cell_height, raster.cell_width),
    )
    return float(steps.sum())


def path_weight(rgraph: RasterGraph, cells: np.ndarray | list[int]) -> float:
    """Accumulated routing weight of a path (sum of step weights)."""
    cells = np.asarray(cells, dtype=np.int64)
    if cells.size < 2:
        return 0.0
    vals = np.asarray(rgraph.matrix[cells[:-1], cells[1:]]).ravel()
    if np.any(vals == 0):
        raise ValueError("path uses a step that is not in the routing graph")
    return float(vals.sum())
