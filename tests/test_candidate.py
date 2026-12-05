"""Candidate network construction: merging, pruning, contraction, connectivity, snapping."""

import json
import random
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from affine import Affine

from pipeline_routing.candidate import (
    CandidateNetworkError,
    Terminals,
    build_candidate_network,
    contract_degree_two,
    merge_paths,
)
from pipeline_routing.config import RoutingConfig
from pipeline_routing.optimise import optimise_network
from pipeline_routing.raster import CostRaster, build_raster_graph, path_length, path_weight

DATA = Path(__file__).parent / "data"


def reference_raster(i=0):
    rec = json.loads((DATA / "reference_rasters.json").read_text())
    r = rec["rasters"][i]
    a = np.array([[np.nan if v is None else v for v in row] for row in r["array"]])
    ras = CostRaster(a, Affine(*r["transform"]), "EPSG:31468")
    pts = r["emitters"] + [dict(r["sink"], q=0.0)]
    x, y = ras.cell_centres([p["row"] for p in pts], [p["col"] for p in pts])
    t = Terminals(
        [f"t{k}" for k in range(len(pts))], x, y, [p["q"] for p in pts], f"t{len(pts) - 1}"
    )
    return ras, t, rec["candidate_reference"]


def check_edges(net, rgraph):
    for a, b, d in net.graph.edges(data=True):
        cells = d["cells"]
        assert {cells[0], cells[-1]} == {a, b} and cells[0] == min(a, b)
        assert d["length"] == pytest.approx(path_length(net.raster, cells), rel=1e-12)
        assert d["routing_weight"] == pytest.approx(path_weight(rgraph, cells), rel=1e-12)


@pytest.mark.parametrize("k", [2, 3])
def test_matches_reference_construction(k):
    ras, t, ref = reference_raster()
    net = build_candidate_network(ras, t, RoutingConfig(neighbours=k))
    exp = ref[f"C_k{k}"]
    res = optimise_network(net.graph, net.sink)
    assert res.final_cost == pytest.approx(exp["final_cost"], rel=1e-9)
    assert res.evaluation.built_length == pytest.approx(exp["final_length_km"] * 1000, rel=1e-9)
    assert net.diagnostics["pruning_converged"]


def test_invariants_lengths_weights_connectivity():
    ras, t, _ = reference_raster()
    rg = build_raster_graph(ras)
    for k in (2, 3, 5, 7):
        net = build_candidate_network(rg, t, RoutingConfig(neighbours=k))
        g = net.graph
        assert nx.is_connected(g)
        assert set(net.terminal_nodes.values()) <= set(g)
        check_edges(net, rg)
        for n, d in g.nodes(data=True):
            if d["kind"] == "junction":
                assert d["supply"] == 0 and g.degree(n) >= 2
        assert sum(d["supply"] for _, d in g.nodes(data=True)) == pytest.approx(sum(t.supply))


def test_deterministic_under_input_order():
    ras, t, _ = reference_raster()
    a = build_candidate_network(ras, t, RoutingConfig(neighbours=5))
    perm = list(range(len(t.ids)))[::-1]
    t2 = Terminals(
        [t.ids[i] for i in perm],
        [t.x[i] for i in perm],
        [t.y[i] for i in perm],
        [t.supply[i] for i in perm],
        t.sink,
    )
    b = build_candidate_network(ras, t2, RoutingConfig(neighbours=5))
    ea = sorted((u, v, d["length"]) for u, v, d in a.graph.edges(data=True))
    eb = sorted((u, v, d["length"]) for u, v, d in b.graph.edges(data=True))
    assert ea == eb


def test_coincident_emitters_keep_identities():
    ras, t, _ = reference_raster()
    x, y = list(t.x), list(t.y)
    ids = list(t.ids) + ["twin"]
    x.append(x[0] + 100.0)  # same 600 m cell as t0
    y.append(y[0])
    sup = list(t.supply) + [123_456.0]
    net = build_candidate_network(ras, Terminals(ids, x, y, sup, t.sink))
    n0 = net.terminal_nodes["t0"]
    assert net.terminal_nodes["twin"] == n0
    assert net.graph.nodes[n0]["terminals"] == ["t0", "twin"]
    assert net.graph.nodes[n0]["supply"] == pytest.approx(t.supply[0] + 123_456.0)
    em = net.emitters()
    assert em["twin"] == (n0, 123_456.0) and em["t0"][0] == n0
    assert net.diagnostics["shared_terminal_cells"] == 1


def test_snapping_records_and_relocation():
    ras, t, _ = reference_raster()
    x, y = list(t.x), list(t.y)
    # NoData corner covers rows 0-3, cols 0-5: put an emitter inside it
    cx, cy = ras.cell_centres(1, 2)
    x.append(float(cx))
    y.append(float(cy))
    ids = list(t.ids) + ["outside"]
    net = build_candidate_network(
        ras,
        Terminals(ids, x, y, list(t.supply) + [5e5], t.sink),
        RoutingConfig(max_snap_distance=2000),
    )
    snap = {s["id"]: s for s in net.diagnostics["terminal_snapping"]}
    assert snap["outside"]["relocated"] and snap["outside"]["distance_m"] > 600
    assert not snap["t1"]["relocated"] and snap["t1"]["distance_m"] == pytest.approx(0, abs=1e-6)
    assert net.diagnostics["relocated_terminals"] == ["outside"]
    assert net.diagnostics["omitted_connection_length_m"] == pytest.approx(
        snap["outside"]["distance_m"]
    )
    with pytest.raises(ValueError, match="more than"):
        build_candidate_network(
            ras,
            Terminals(ids, x, y, list(t.supply) + [5e5], t.sink),
            RoutingConfig(max_snap_distance=500),
        )


def test_disconnected_diagnostic_and_augmentation():
    v = np.ones((30, 30))
    v[:, 14:16] = 50.0  # expensive but passable divide
    ras = CostRaster(v, Affine(600, 0, 0, 0, -600, 0), "EPSG:3035")
    rows = [2, 4, 6, 3, 24, 26, 25]
    cols = [2, 4, 3, 8, 24, 26, 20]
    x, y = ras.cell_centres(rows, cols)
    t = Terminals(list(range(7)), x, y, [1e5] * 6 + [0.0], 6)
    with pytest.raises(CandidateNetworkError, match="disconnected"):
        build_candidate_network(ras, t, RoutingConfig(neighbours=2))
    net = build_candidate_network(ras, t, RoutingConfig(neighbours=2, connect_components=True))
    assert nx.is_connected(net.graph) and len(net.diagnostics["connections_added"]) == 1
    # truly separated regions cannot be joined
    v2 = v.copy()
    v2[:, 14:16] = np.nan
    ras2 = CostRaster(v2, Affine(600, 0, 0, 0, -600, 0), "EPSG:3035")
    with pytest.raises(CandidateNetworkError, match="not connected by passable"):
        build_candidate_network(ras2, t, RoutingConfig(neighbours=2, connect_components=True))


def test_parallel_alternatives_preserved():
    ras = CostRaster(np.ones((7, 7)), Affine(600, 0, 0, 0, -600, 0), "EPSG:3035")
    rg = build_raster_graph(ras)
    w = 7
    a, b = 3 * w + 0, 3 * w + 6
    upper = [a, 2 * w + 1, 1 * w + 2, 1 * w + 3, 1 * w + 4, 2 * w + 5, b]
    lower = [a, 4 * w + 1, 5 * w + 2, 5 * w + 3, 5 * w + 4, 4 * w + 5, b]
    g, st = merge_paths(rg, [np.array(upper), np.array(lower)], {a, b})
    assert st["parallel_alternatives_split"] == 1
    assert g.number_of_edges() == 3
    assert g.size("length") == pytest.approx(path_length(ras, upper) + path_length(ras, lower))
    # contraction must not merge the split alternative back into a parallel edge
    h, k = contract_degree_two(g, {a, b})
    assert k == 0 and h.number_of_edges() == 3


def test_contraction_conserves_length_weight_and_geometry():
    ras = CostRaster(
        np.arange(1, 50, dtype=float).reshape(7, 7), Affine(600, 0, 0, 0, -600, 0), "EPSG:3035"
    )
    rg = build_raster_graph(ras)
    rng = random.Random(0)
    for _ in range(20):
        chain = [rng.randrange(7)]
        for _c in range(1, 7):
            chain.append(_c * 7 + max(0, min(6, (chain[-1] % 7) + rng.choice((-1, 0, 1)))))
        cells = np.array(chain)
        keep = {int(cells[0]), int(cells[-1])}
        g, _ = merge_paths(rg, [cells], keep | {int(cells[3])})
        h, k = contract_degree_two(g, keep)
        assert h.number_of_edges() == 1
        ((u, v, d),) = h.edges(data=True)
        assert d["length"] == pytest.approx(path_length(ras, cells))
        assert d["routing_weight"] == pytest.approx(path_weight(rg, cells))
        assert sorted(d["cells"]) == sorted(cells.tolist())
