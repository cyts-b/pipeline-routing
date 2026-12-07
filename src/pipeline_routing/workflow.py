"""End-to-end workflow: cost raster -> candidate network -> optimised network -> export.

Scenario files (TOML) combine inputs and parameters::

    [scenario]
    name = "example"
    cost_raster = "data/cost.tif"        # or: surface = "surface.toml" (see surface module)
    sink = "S1"                          # id of the sink in the sink table
    # or, for an approximate regional pre-assignment to several sinks:
    # regional_sinks = ["S1", "S2"]

    [scenario.emitters]
    path = "data/emitters.csv"
    id = "id"
    x = "lon"
    y = "lat"
    crs = "EPSG:4326"
    supply = "t_per_year"
    query = ""                           # optional pandas query to select rows

    [scenario.sinks]
    path = "data/sinks.csv"
    id = "id"
    x = "x"
    y = "y"
    crs = "EPSG:3035"

    [cost]           # CostModel fields, or model = "costs.py:func" + [cost.parameters]
    [routing]        # RoutingConfig fields
    [optimisation]   # OptimisationConfig fields

Relative paths are resolved against the scenario file's directory.

With ``regional_sinks`` the emitters are first assigned to the listed sinks by the
capacity-dependent Euclidean pre-assignment (:mod:`pipeline_routing.clustering`); one
single-sink network is then routed and optimised per region. The sum of the regional
networks is not a globally optimised multi-sink network.
"""

from __future__ import annotations

import resource
import sys
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from .candidate import CandidateNetwork, Terminals, build_candidate_network
from .clustering import ClusteringResult, assign_emitters_to_sinks
from .config import WorkflowConfig, config_from_dict
from .io import export_results, read_points, terminals_from_frames, to_json
from .optimise import OptimisationResult, optimise_network
from .raster import CostRaster, RasterGraph, build_raster_graph, load_cost_raster


def peak_memory_mb() -> float:
    """Peak resident set size of this process (MB, Linux/macOS)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024.0**2 if sys.platform == "darwin" else r / 1024.0


@dataclass
class WorkflowResult:
    """Outputs of :func:`run_workflow`."""

    candidate: CandidateNetwork
    optimisation: OptimisationResult
    timings: dict[str, float] = field(default_factory=dict)
    peak_memory_mb: float = 0.0
    files: dict[str, str] = field(default_factory=dict)


def run_workflow(
    raster: CostRaster,
    terminals: Terminals,
    config: WorkflowConfig | None = None,
    out_dir: str | Path | None = None,
    terminal_table: pd.DataFrame | None = None,
    extra_summary: dict[str, Any] | None = None,
    raster_graph: RasterGraph | None = None,
) -> WorkflowResult:
    """Run candidate construction and optimisation for one sink; optionally export.

    ``raster_graph`` may pass a graph already built from ``raster`` with the same routing
    settings, to avoid rebuilding it for several networks on the same raster.
    """
    cfg = config or WorkflowConfig()
    t: dict[str, float] = {}
    t0 = time.perf_counter()
    rg = raster_graph or build_raster_graph(
        raster, cfg.routing.invalid_cells, cfg.routing.fallback_cost
    )
    t["raster_graph_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    cand = build_candidate_network(rg, terminals, cfg.routing)
    t["candidate_network_s"] = time.perf_counter() - t0
    del rg
    t0 = time.perf_counter()
    res = optimise_network(cand.graph, cand.sink, cfg.cost, cfg.optimisation)
    t["optimisation_s"] = time.perf_counter() - t0
    out = WorkflowResult(cand, res, t, peak_memory_mb())
    if out_dir is not None:
        summ = {
            "config": cfg.to_dict(),
            "timings": t,
            "peak_memory_mb": out.peak_memory_mb,
            **(extra_summary or {}),
        }
        out.files = export_results(out_dir, cand, res, terminal_table, summ)
    return out


def load_scenario(path: str | Path) -> tuple[dict[str, Any], WorkflowConfig, Path]:
    """Read a scenario TOML file. Returns (scenario table, configuration, base directory)."""
    path = Path(path)
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    if "scenario" not in data:
        raise ValueError(f"{path}: missing [scenario] table")
    cfg = config_from_dict(
        {k: v for k, v in data.items() if k in ("cost", "routing", "optimisation")},
        base_dir=path.parent,
    )
    return data["scenario"], cfg, path.parent


def _scenario_raster(scn: dict[str, Any], base: Path, meta: dict[str, Any]) -> CostRaster:
    if "cost_raster" in scn:
        meta["cost_raster"] = scn["cost_raster"]
        return load_cost_raster(base / scn["cost_raster"])
    if "surface" in scn:
        from .surface import build_cost_surface_from_config

        sp = base / scn["surface"]
        with open(sp, "rb") as fh:
            table = tomllib.load(fh)["surface"]
        surf = build_cost_surface_from_config(table, sp.parent / scn.get("surface_data", "data"))
        meta["cost_surface"] = {"config": scn["surface"], "metadata": surf.metadata}
        return surf.raster
    raise ValueError("scenario needs 'cost_raster' or 'surface'")


def _scenario_points(
    scn: dict[str, Any], base: Path, raster: CostRaster
) -> tuple[pd.DataFrame, pd.DataFrame]:
    def pts(tbl: dict[str, Any], supply: bool) -> pd.DataFrame:
        return read_points(
            base / tbl["path"],
            tbl["id"],
            tbl["x"],
            tbl["y"],
            tbl["crs"],
            raster.crs,
            tbl.get("supply") if supply else None,
            tbl.get("query") or None,
        )

    return pts(scn["emitters"], True), pts(scn["sinks"], False)


def scenario_inputs(
    scn: dict[str, Any], base: Path
) -> tuple[CostRaster, pd.DataFrame, pd.Series, dict]:
    """Cost raster, emitter table and sink row of a single-sink scenario."""
    if "sink" not in scn:
        raise ValueError("single-sink scenario needs 'sink'")
    meta: dict[str, Any] = {"name": scn.get("name", "")}
    raster = _scenario_raster(scn, base, meta)
    em, sk = _scenario_points(scn, base, raster)
    sel = sk[sk["id"] == str(scn["sink"])]
    if len(sel) != 1:
        raise ValueError(f"sink {scn['sink']!r} not found in the sink table")
    meta["sink"] = str(scn["sink"])
    meta["n_emitters"] = len(em)
    meta["total_supply_t_per_year"] = float(em["supply"].sum())
    return raster, em, sel.iloc[0], meta


@dataclass
class RegionalResult:
    """Outputs of :func:`run_regional_workflow`."""

    clustering: ClusteringResult
    regions: dict[str, WorkflowResult]
    """Sink id -> single-sink result (regions without emitters are omitted)."""
    total_cost: float
    timings: dict[str, float] = field(default_factory=dict)
    peak_memory_mb: float = 0.0


def run_regional_workflow(
    raster: CostRaster,
    emitters: pd.DataFrame,
    sinks: pd.DataFrame,
    config: WorkflowConfig | None = None,
    out_dir: str | Path | None = None,
    extra_summary: dict[str, Any] | None = None,
    candidate_pairs: int = 30,
) -> RegionalResult:
    """Approximate multi-sink design: regional pre-assignment, then single-sink networks.

    ``emitters`` and ``sinks`` are frames from :func:`pipeline_routing.io.read_points`
    (coordinates in the raster CRS). The emitters are assigned to sinks by
    :func:`pipeline_routing.clustering.assign_emitters_to_sinks` (Euclidean distances,
    capacity-dependent costs); each region is then routed on the raster and optimised as
    a single-sink network. Results are exported to ``out_dir/<sink id>/`` and a combined
    ``out_dir/summary.json``.
    """
    cfg = config or WorkflowConfig()
    t: dict[str, float] = {}
    t0 = time.perf_counter()
    em = [(str(r.id), float(r.x), float(r.y), float(r.supply)) for r in emitters.itertuples()]
    sk = [(str(r.id), float(r.x), float(r.y)) for r in sinks.itertuples()]
    cl = assign_emitters_to_sinks(em, sk, cfg.cost, candidate_pairs=candidate_pairs)
    t["assignment_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    rg = build_raster_graph(raster, cfg.routing.invalid_cells, cfg.routing.fallback_cost)
    t["raster_graph_s"] = time.perf_counter() - t0
    regions: dict[str, WorkflowResult] = {}
    out = Path(out_dir) if out_dir is not None else None
    for sid in sinks["id"].astype(str):
        members = cl.groups[sid]
        if not members:
            continue
        e = emitters[emitters["id"].astype(str).isin(members)]
        srow = sinks[sinks["id"].astype(str) == sid].iloc[0]
        table = pd.concat(
            [e.assign(role="emitter"), srow.to_frame().T.assign(role="sink", supply=0.0)],
            ignore_index=True,
        )
        regions[sid] = run_workflow(
            raster,
            terminals_from_frames(e, srow),
            cfg,
            out / sid if out is not None else None,
            table,
            {"region": {"sink": sid, "n_emitters": len(e)}},
            raster_graph=rg,
        )
        t[f"region_{sid}_s"] = sum(regions[sid].timings.values())
    del rg
    total = sum(r.optimisation.final_cost for r in regions.values())
    res = RegionalResult(cl, regions, total, t, peak_memory_mb())
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        summary = {
            **(extra_summary or {}),
            "method": (
                "capacity-dependent Euclidean pre-assignment followed by independent "
                "single-sink routing and optimisation per region (approximation; not a "
                "global multi-sink optimum)"
            ),
            "assignment": cl.assignment,
            "euclidean_objective": cl.objective,
            "euclidean_initial_objective": cl.initial_objective,
            "assignment_iterations": cl.iterations,
            "assignment_converged": cl.converged,
            "regions": {
                sid: {
                    "emitters": cl.groups[sid],
                    "supply_t_per_year": float(
                        emitters[emitters["id"].astype(str).isin(cl.groups[sid])]["supply"].sum()
                    ),
                    "cost": r.optimisation.final_cost,
                    "built_length_m": r.optimisation.evaluation.built_length,
                    "search_converged": r.optimisation.search_converged,
                }
                for sid, r in regions.items()
            },
            "empty_regions": [s for s in cl.groups if not cl.groups[s]],
            "total_cost": total,
            "timings": t,
            "peak_memory_mb": res.peak_memory_mb,
        }
        to_json(summary, out / "summary.json")
    return res


def run_scenario(
    path: str | Path, out_dir: str | Path, config: WorkflowConfig | None = None
) -> WorkflowResult | RegionalResult:
    """Run a scenario file end to end and export results to ``out_dir``.

    Returns a :class:`WorkflowResult` for single-sink scenarios (``sink``) and a
    :class:`RegionalResult` for scenarios with ``regional_sinks``.
    """
    scn, cfg, base = load_scenario(path)
    if "regional_sinks" in scn:
        if "sink" in scn:
            raise ValueError("give either 'sink' or 'regional_sinks', not both")
        meta: dict[str, Any] = {"name": scn.get("name", "")}
        raster = _scenario_raster(scn, base, meta)
        em, sk = _scenario_points(scn, base, raster)
        ids = [str(s) for s in scn["regional_sinks"]]
        missing = set(ids) - set(sk["id"])
        if missing:
            raise ValueError(f"sink(s) {sorted(missing)} not found in the sink table")
        sel = sk.set_index("id").loc[ids].reset_index()
        meta["n_emitters"] = len(em)
        meta["total_supply_t_per_year"] = float(em["supply"].sum())
        meta["regional_sinks"] = ids
        return run_regional_workflow(raster, em, sel, config or cfg, out_dir, {"scenario": meta})
    raster, em, sink, meta = scenario_inputs(scn, base)
    terms = terminals_from_frames(em, sink)
    table = pd.concat(
        [em.assign(role="emitter"), sink.to_frame().T.assign(role="sink", supply=0.0)],
        ignore_index=True,
    )
    return run_workflow(raster, terms, config or cfg, out_dir, table, {"scenario": meta})
