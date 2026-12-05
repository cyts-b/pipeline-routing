"""Sparse raster graph and least-cost routing against a NetworkX reference."""

import json
import math
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from affine import Affine

from pipeline_routing.raster import (
    CostRaster,
    build_raster_graph,
    load_cost_raster,
    path_length,
    path_weight,
    save_cost_raster,
    snap_points,
)
from pipeline_routing.routing import least_cost_paths, nearest_pairs

CRS = "EPSG:3035"
DATA = Path(__file__).parent / "data"


def nx_reference(values, cw, ch, invalid="block", fallback=100.0):
    """Straightforward NetworkX 8-neighbour graph (loops over cells)."""
    h, w = values.shape
    g = nx.Graph()

    def val(r, c):
        v = values[r, c]
        ok = math.isfinite(v) and v > 0
        if ok:
            return v
        return None if invalid == "block" else fallback

    for r in range(h):
        for c in range(w):
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                r2, c2 = r + dr, c + dc
                if not (0 <= r2 < h and 0 <= c2 < w):
                    continue
                a, b = val(r, c), val(r2, c2)
                if a is None or b is None:
                    continue
                step = math.hypot(cw * abs(dc), ch * abs(dr))
                g.add_edge(r * w + c, r2 * w + c2, weight=(a + b) / 2 * step)
    return g


def raster(values, a=600.0, e=-600.0):
    return CostRaster(np.asarray(values, float), Affine(a, 0, 4e6, 0, e, 3e6), CRS)


def test_two_by_two_weights_and_blocking():
    r = raster([[1.0, 3.0], [5.0, np.nan]])
    g = build_raster_graph(r)
    m = g.matrix
    assert m[0, 1] == pytest.approx(2.0 * 600)
    assert m[0, 2] == pytest.approx(3.0 * 600)
    assert m[1, 2] == pytest.approx(4.0 * 600 * math.sqrt(2))
    assert m[0, 3] == 0 and g.n_edges == 3
    gf = build_raster_graph(r, "fallback", 100.0)
    assert gf.matrix[0, 3] == pytest.approx(50.5 * 600 * math.sqrt(2))
    assert gf.n_edges == 6
    assert (m != m.T).nnz == 0


def test_complete_boundary_edges():
    h, w = 5, 7
    g = build_raster_graph(raster(np.ones((h, w))))
    expected = h * (w - 1) + (h - 1) * w + 2 * (h - 1) * (w - 1)
    assert g.n_edges == expected


def test_matches_networkx_reference_graph():
    rng = np.random.default_rng(0)
    v = rng.uniform(0.25, 30, (9, 11))
    v[2, 3] = np.nan
    v[5, 5:8] = -1
    for inv in ("block", "fallback"):
        g = build_raster_graph(raster(v, 500, -700), inv)
        ref = nx_reference(v, 500, 700, inv)
        assert g.n_edges == ref.number_of_edges()
        for a, b, d in ref.edges(data=True):
            assert g.matrix[a, b] == pytest.approx(d["weight"], rel=1e-14)


def test_non_square_and_flipped_cells():
    r = raster(np.ones((3, 3)), a=-200.0, e=300.0)
    assert r.cell_width == 200 and r.cell_height == 300
    assert path_length(r, [0, 1, 5, 8]) == pytest.approx(200 + math.hypot(200, 300) + 300)


def test_rejects_unsupported_georeferencing():
    with pytest.raises(ValueError, match="not projected"):
        CostRaster(np.ones((2, 2)), Affine(0.01, 0, 6, 0, -0.01, 52), "EPSG:4326")
    with pytest.raises(ValueError, match="rotated"):
        CostRaster(np.ones((2, 2)), Affine(600, 10, 0, 0, -600, 0), CRS)
    with pytest.raises(ValueError, match="CRS"):
        CostRaster(np.ones((2, 2)), Affine(600, 0, 0, 0, -600, 0), None)


def test_feet_crs_converted_to_metres():
    r = CostRaster(np.ones((2, 2)), Affine(100, 0, 0, 0, -100, 0), "EPSG:2227")  # US survey feet
    assert r.cell_width == pytest.approx(30.48006096, rel=1e-6)


def test_paths_match_networkx_costs_and_lengths():
    rng = np.random.default_rng(1)
    v = rng.uniform(0.5, 20, (25, 30))
    v[:, 14] = 50.0
    v[10:13, :20] = np.nan
    r = raster(v)
    g = build_raster_graph(r)
    ref = nx_reference(v, 600, 600)
    pts = rng.choice(np.flatnonzero(np.isfinite(v)), 8, replace=False)
    pairs = [(i, j) for i in range(8) for j in range(i + 1, 8)]
    paths, unreachable = least_cost_paths(g, pts, pairs, max_simultaneous_sources=3)
    assert not unreachable and len(paths) == len(pairs)
    for (i, j), p in paths.items():
        dref = nx.dijkstra_path_length(ref, int(pts[i]), int(pts[j]))
        assert p.routing_weight == pytest.approx(dref, rel=1e-12)
        assert {int(p.cells[0]), int(p.cells[-1])} == {int(pts[i]), int(pts[j])}
        assert path_weight(g, p.cells) == pytest.approx(p.routing_weight, rel=1e-12)
        assert p.length == pytest.approx(path_length(r, p.cells))
        assert (
            p.length
            >= math.hypot(*np.subtract(divmod(pts[i], 30), divmod(pts[j], 30))) * 600 - 1e-6
        )


def test_diagonal_moves_and_unique_path_topology():
    v = np.ones((5, 5))
    g = build_raster_graph(raster(v))
    paths, _ = least_cost_paths(g, [0, 24], [(0, 1)])
    assert paths[(0, 1)].cells.tolist() == [0, 6, 12, 18, 24]
    assert paths[(0, 1)].length == pytest.approx(4 * 600 * math.sqrt(2))


def test_equal_cost_alternatives_have_equal_cost():
    v = np.ones((3, 3))
    g = build_raster_graph(raster(v))
    ref = nx_reference(v, 600, 600)
    paths, _ = least_cost_paths(g, [3, 5], [(0, 1)])  # left-middle to right-middle
    assert paths[(0, 1)].routing_weight == pytest.approx(nx.dijkstra_path_length(ref, 3, 5))


def test_disconnected_regions_reported():
    v = np.ones((5, 5))
    v[:, 2] = np.nan
    g = build_raster_graph(raster(v))
    paths, unreachable = least_cost_paths(g, [0, 4, 20], [(0, 1), (0, 2)])
    assert unreachable == [(0, 1)] and (0, 2) in paths


def test_snapping():
    v = np.ones((4, 4))
    v[0, 0] = np.nan
    r = raster(v)
    g = build_raster_graph(r)
    x0, y0 = r.cell_centres(0, 0)
    s = snap_points(g, [x0, x0 - 2000, x0 + 610], [y0, y0, y0])
    assert s.moved.tolist() == [True, True, False]
    assert (s.rows[0], s.cols[0]) in {(0, 1), (1, 0)}
    assert s.distance[0] == pytest.approx(600)
    with pytest.raises(ValueError, match="more than"):
        snap_points(g, [x0 - 5000], [y0], max_distance=1000)


def test_nearest_pairs_dedup_ties_and_cap():
    x = [0, 1, 3, 6, 10]
    y = [0] * 5
    assert nearest_pairs(x, y, 1) == [(0, 1), (1, 2), (2, 3), (3, 4)]
    allp = nearest_pairs(x, y, 14)  # capped at n - 1
    assert len(allp) == 10
    # tie: point 1 is equidistant from 0 and 2 -> lower index first
    assert nearest_pairs([0, 1, 2], [0, 0, 0], 1) == [(0, 1), (1, 2)]


def test_reference_raster_fixture_pairs():
    rec = json.loads((DATA / "reference_rasters.json").read_text())["rasters"][0]
    pts = [(e["row"], e["col"]) for e in rec["emitters"]] + [
        (rec["sink"]["row"], rec["sink"]["col"])
    ]
    rows, cols = zip(*pts, strict=True)
    assert len(nearest_pairs(cols, rows, 3)) == rec["reference"]["distinct_pairs"]


def test_raster_round_trip(tmp_path):
    v = np.array([[1.0, 2.5], [np.nan, 1e-3]])
    r = raster(v)
    save_cost_raster(r, tmp_path / "c.tif")
    r2 = load_cost_raster(tmp_path / "c.tif")
    np.testing.assert_array_equal(np.isnan(r2.values), np.isnan(v))
    np.testing.assert_array_equal(r2.values[~np.isnan(v)], v[~np.isnan(v)])
    assert r2.transform == r.transform and r2.crs == r.crs
