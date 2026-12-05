"""End-to-end workflow: cost raster -> candidate network -> optimised network -> export.

Scenario files (TOML) combine inputs and parameters::

    [scenario]
    name = "example"
    cost_raster = "data/cost.tif"        # or: surface = "surface.toml" (see surface module)
    sink = "S1"                          # id of the sink in the sink table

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

    [cost]           # CostModel fields
    [routing]        # RoutingConfig fields
    [optimisation]   # OptimisationConfig fields

Relative paths are resolved against the scenario file's directory.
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
from .config import WorkflowConfig, config_from_dict
from .io import export_results, read_points, terminals_from_frames
from .optimise import OptimisationResult, optimise_network
from .raster import CostRaster, build_raster_graph, load_cost_raster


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
) -> WorkflowResult:
    """Run candidate construction and optimisation for one sink; optionally export."""
    cfg = config or WorkflowConfig()
    t: dict[str, float] = {}
    t0 = time.perf_counter()
    rg = build_raster_graph(raster, cfg.routing.invalid_cells, cfg.routing.fallback_cost)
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
        {k: v for k, v in data.items() if k in ("cost", "routing", "optimisation")}
    )
    return data["scenario"], cfg, path.parent


def scenario_inputs(
    scn: dict[str, Any], base: Path
) -> tuple[CostRaster, pd.DataFrame, pd.Series, dict]:
    """Cost raster, emitter table and sink row of a scenario."""
    meta: dict[str, Any] = {"name": scn.get("name", "")}
    if "cost_raster" in scn:
        raster = load_cost_raster(base / scn["cost_raster"])
        meta["cost_raster"] = scn["cost_raster"]
    elif "surface" in scn:
        from .surface import build_cost_surface_from_config

        sp = base / scn["surface"]
        with open(sp, "rb") as fh:
            table = tomllib.load(fh)["surface"]
        surf = build_cost_surface_from_config(table, sp.parent / scn.get("surface_data", "data"))
        raster = surf.raster
        meta["cost_surface"] = {"config": scn["surface"], "metadata": surf.metadata}
    else:
        raise ValueError("scenario needs 'cost_raster' or 'surface'")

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

    em = pts(scn["emitters"], True)
    sk = pts(scn["sinks"], False)
    sel = sk[sk["id"] == str(scn["sink"])]
    if len(sel) != 1:
        raise ValueError(f"sink {scn['sink']!r} not found in the sink table")
    meta["sink"] = str(scn["sink"])
    meta["n_emitters"] = len(em)
    meta["total_supply_t_per_year"] = float(em["supply"].sum())
    return raster, em, sel.iloc[0], meta


def run_scenario(
    path: str | Path, out_dir: str | Path, config: WorkflowConfig | None = None
) -> WorkflowResult:
    """Run a scenario file end to end and export results to ``out_dir``."""
    scn, cfg, base = load_scenario(path)
    raster, em, sink, meta = scenario_inputs(scn, base)
    terms = terminals_from_frames(em, sink)
    table = pd.concat(
        [em.assign(role="emitter"), sink.to_frame().T.assign(role="sink", supply=0.0)],
        ignore_index=True,
    )
    return run_workflow(raster, terms, config or cfg, out_dir, table, {"scenario": meta})
