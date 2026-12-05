"""Deterministic synthetic demonstration data (no external files).

The single-sink example is a 60 x 90 grid of 500 m cells (30 km x 45 km) in EPSG:3035 with

* a base cost of 1 and two settlements (population-class-like multipliers 4 to 25),
* a river crossing the area (x10) with a lake that is NoData (impassable),
* a protected area (x10),
* an existing pipeline corridor (x0.25),
* twelve emitters (0.1-2.5 Mt CO2/yr) and one sink at the coast-like eastern edge.

The multi-sink example adds two further sinks for regional clustering.
"""

from __future__ import annotations

import numpy as np
from affine import Affine

from .candidate import Terminals
from .raster import CostRaster

CRS = "EPSG:3035"
CELL = 500.0
ORIGIN = (4_200_000.0, 3_100_000.0)  # upper-left corner (x, y)
SHAPE = (60, 90)

EMITTERS = [
    # id, row, col, supply t/yr
    ("E01", 8, 6, 1_200_000.0),
    ("E02", 14, 15, 450_000.0),
    ("E03", 22, 8, 2_500_000.0),
    ("E04", 40, 10, 800_000.0),
    ("E05", 52, 20, 300_000.0),
    ("E06", 30, 28, 650_000.0),
    ("E07", 9, 40, 1_000_000.0),
    ("E08", 47, 42, 150_000.0),
    ("E09", 20, 55, 900_000.0),
    ("E10", 36, 60, 1_700_000.0),
    ("E11", 55, 64, 100_000.0),
    ("E12", 12, 70, 550_000.0),
]
SINK = ("SINK", 30, 87)
EXTRA_SINKS = [("SINK_N", 2, 30), ("SINK_S", 58, 35)]


def synthetic_cost_raster() -> CostRaster:
    """Cost raster of the synthetic example."""
    h, w = SHAPE
    r, c = np.mgrid[0:h, 0:w]
    v = np.ones((h, w))
    # settlements: radial population classes squared
    for rr, cc, rad in ((18, 22, 7.0), (42, 52, 6.0)):
        d = np.hypot(r - rr, c - cc)
        cls = np.clip(np.ceil((rad - d) / rad * 5), 1, 5)
        v = np.where(d < rad, np.maximum(v, cls**2), v)
    # river: meandering from north to south around column 35
    river_col = (35 + 4 * np.sin(np.arange(h) / 7.0)).round().astype(int)
    for i, cc in enumerate(river_col):
        v[i, cc : cc + 2] *= 10
    # lake (NoData) on the river
    v[(r - 27) ** 2 / 16 + (c - 36) ** 2 / 9 < 1] = np.nan
    # protected area
    v[34:46, 66:80] *= 10
    # existing pipeline corridor (row 24 from column 40 to the east edge)
    v[24, 40:] *= 0.25
    t = Affine(CELL, 0, ORIGIN[0], 0, -CELL, ORIGIN[1])
    return CostRaster(v, t, CRS)


def _xy(raster: CostRaster, rows, cols):
    return raster.cell_centres(np.asarray(rows), np.asarray(cols))


def synthetic_terminals(raster: CostRaster | None = None) -> Terminals:
    """Emitters and the sink of the single-sink example."""
    raster = raster or synthetic_cost_raster()
    pts = [(e[0], e[1], e[2], e[3]) for e in EMITTERS] + [(SINK[0], SINK[1], SINK[2], 0.0)]
    x, y = _xy(raster, [p[1] for p in pts], [p[2] for p in pts])
    # offsets inside the cells so that snapping distances are non-trivial
    x = x + 120.0
    y = y - 80.0
    return Terminals([p[0] for p in pts], list(x), list(y), [p[3] for p in pts], SINK[0])


def synthetic_sinks(raster: CostRaster | None = None) -> list[tuple[str, float, float]]:
    """All three sinks of the multi-sink example as ``(id, x, y)``."""
    raster = raster or synthetic_cost_raster()
    s = [SINK, *EXTRA_SINKS]
    x, y = _xy(raster, [p[1] for p in s], [p[2] for p in s])
    return [(p[0], float(a), float(b)) for p, a, b in zip(s, x, y, strict=True)]


def run_synthetic_example(out_dir, figures: bool = True) -> dict:
    """Run the complete synthetic demonstration and write results to ``out_dir``.

    Single sink: candidate network, then Algorithm A, Algorithm A+B and multi-start A on the
    same candidate graph. Multi-sink: regional clustering of the emitters to three sinks,
    then an independent single-sink optimisation per region.
    """
    from pathlib import Path

    from .candidate import build_candidate_network
    from .clustering import assign_emitters_to_sinks
    from .config import OptimisationConfig, WorkflowConfig
    from .io import export_results, to_json
    from .optimise import optimise_network
    from .raster import build_raster_graph, save_cost_raster

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = WorkflowConfig()
    raster = synthetic_cost_raster()
    save_cost_raster(raster, out / "cost_raster.tif")
    terms = synthetic_terminals(raster)
    rg = build_raster_graph(raster, cfg.routing.invalid_cells, cfg.routing.fallback_cost)
    cand = build_candidate_network(rg, terms, cfg.routing)
    results = {}
    summary: dict = {
        "candidate": {k: v for k, v in cand.diagnostics.items() if k != "terminal_supply"}
    }
    for method in ("a", "a+b", "multistart"):
        oc = OptimisationConfig(method=method, multistart_starts=20)
        res = optimise_network(cand.graph, cand.sink, cfg.cost, oc)
        results[method] = res
        export_results(out / method.replace("+", ""), cand, res)
        summary[method] = {
            k: v
            for k, v in res.summary().items()
            if k not in ("history", "config", "cost_model", "starts")
        }
    # multi-sink: Euclidean pre-assignment, then routed single-sink networks
    sinks = synthetic_sinks(raster)
    em = [
        (i, x, y, q)
        for i, x, y, q in zip(terms.ids, terms.x, terms.y, terms.supply, strict=True)
        if i != terms.sink
    ]
    cl = assign_emitters_to_sinks(em, sinks, cfg.cost)
    regions = {}
    for sid, sx, sy in sinks:
        members = [e for e in em if cl.assignment[e[0]] == sid]
        if not members:
            regions[sid] = {"emitters": [], "cost": 0.0}
            continue
        t = Terminals(
            [e[0] for e in members] + [sid],
            [e[1] for e in members] + [sx],
            [e[2] for e in members] + [sy],
            [e[3] for e in members] + [0.0],
            sid,
        )
        c = build_candidate_network(rg, t, cfg.routing)
        r = optimise_network(c.graph, c.sink, cfg.cost, cfg.optimisation)
        export_results(out / "multi_sink" / sid, c, r)
        regions[sid] = {
            "emitters": [e[0] for e in members],
            "cost": r.final_cost,
            "built_length_m": r.evaluation.built_length,
            "converged": r.search_converged,
        }
    summary["multi_sink"] = {
        "assignment": cl.assignment,
        "euclidean_objective": cl.objective,
        "euclidean_initial_objective": cl.initial_objective,
        "iterations": cl.iterations,
        "regions": regions,
        "total_routed_cost": sum(v["cost"] for v in regions.values()),
    }
    to_json(summary, out / "summary.json")
    if figures:
        from . import plotting as P

        P.save(P.plot_cost_raster(raster), out / "fig_cost_raster.png")
        P.save(P.plot_candidate_network(cand, paths=True), out / "fig_candidate_network.png")
        P.save(P.plot_network(cand, results["a+b"], tree="initial"), out / "fig_initial_tree.png")
        P.save(P.plot_network(cand, results["a+b"]), out / "fig_optimised_network.png")
        P.save(
            P.plot_convergence(
                {"A": results["a"], "A+B": results["a+b"], "multi-start A": results["multistart"]}
            ),
            out / "fig_convergence.png",
        )
    return summary
