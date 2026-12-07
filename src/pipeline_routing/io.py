"""Reading terminals and candidate graphs, and exporting networks.

Formats: CSV for tables, GeoPackage for geometries, JSON for graphs, summaries and
configuration. No binary serialisation (pickle) is used.

Terminal table schema (CSV): one row per terminal with an identifier column, two
coordinate columns in a stated CRS and, for emitters, a supply column in t/yr.
"""

from __future__ import annotations

import json
from collections.abc import Hashable
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer

from .candidate import CandidateNetwork, Terminals, edge_coordinates
from .cost import is_default_model, model_attributes, model_flow_unit, model_unit
from .evaluation import marginal_emitter_costs
from .optimise import OptimisationResult
from .raster import CostRaster


def read_points(
    path: str | Path,
    id_column: str,
    x_column: str,
    y_column: str,
    crs: str,
    target_crs: CRS | str,
    supply_column: str | None = None,
    query: str | None = None,
) -> pd.DataFrame:
    """Read a CSV point table and transform coordinates to ``target_crs``.

    Returns a frame with ``id``, ``x_src``, ``y_src``, ``x``, ``y`` and ``supply``
    (t/yr; 0 if no supply column) plus the original columns.
    """
    df = pd.read_csv(path, dtype={id_column: str})
    if query:
        df = df.query(query).copy()
    tr = Transformer.from_crs(
        CRS.from_user_input(crs), CRS.from_user_input(target_crs), always_xy=True
    )
    x, y = tr.transform(df[x_column].to_numpy(float), df[y_column].to_numpy(float))
    out = df.copy()
    ids = df[id_column].astype(str)
    if "id" in out.columns:
        out = out.drop(columns="id")
    out.insert(0, "id", ids)
    out["x_src"], out["y_src"] = df[x_column], df[y_column]
    out["x"], out["y"] = x, y
    out["supply"] = df[supply_column].astype(float) if supply_column else 0.0
    if out["id"].duplicated().any():
        raise ValueError(f"duplicate identifiers in {path}")
    if not np.all(np.isfinite(out[["x", "y"]].to_numpy())):
        raise ValueError(f"non-finite coordinates in {path}")
    return out


def terminals_from_frames(emitters: pd.DataFrame, sink: pd.Series) -> Terminals:
    """Combine an emitter frame and one sink row (both from :func:`read_points`)."""
    if str(sink["id"]) in set(emitters["id"]):
        raise ValueError("sink id coincides with an emitter id")
    return Terminals(
        list(emitters["id"]) + [str(sink["id"])],
        list(emitters["x"]) + [float(sink["x"])],
        list(emitters["y"]) + [float(sink["y"])],
        list(emitters["supply"]) + [0.0],
        str(sink["id"]),
    )


# ------------------------------------------------------------------ candidate graph JSON
def write_candidate_graph(
    net: CandidateNetwork | nx.Graph, path: str | Path, sink: Hashable | None = None
) -> None:
    """Write a candidate graph as node-link JSON (cells and terminal lists included)."""
    g = net.graph if isinstance(net, CandidateNetwork) else net
    s = net.sink if isinstance(net, CandidateNetwork) else sink
    data = nx.node_link_data(g, edges="edges")
    data["sink"] = s
    Path(path).write_text(json.dumps(data, default=_jsonable))


def read_candidate_graph(path: str | Path) -> tuple[nx.Graph, Hashable]:
    """Read a candidate graph written by :func:`write_candidate_graph` (or any node-link
    JSON with ``supply`` node and ``length`` edge attributes and a top-level ``sink``)."""
    data = json.loads(Path(path).read_text())
    sink = data.pop("sink")
    g = nx.node_link_graph(data, edges="edges")
    return g, sink


def _jsonable(o: Any) -> Any:
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, set | frozenset | tuple):
        return list(o)
    raise TypeError(type(o))


def to_json(obj: Any, path: str | Path) -> None:
    """Write JSON with numpy values converted."""
    Path(path).write_text(json.dumps(obj, indent=1, default=_jsonable))


# ------------------------------------------------------------------ geometry export
def _line(raster: CostRaster | None, g: nx.Graph, u, v, d):
    from shapely.geometry import LineString

    if raster is not None and "cells" in d:
        xy = edge_coordinates(raster, d["cells"])
        if len(xy) < 2:
            xy = np.vstack([xy, xy])
        line = LineString(xy)
        # orient from u to v
        if d["cells"][0] != u:
            line = LineString(xy[::-1])
        return line
    a, b = g.nodes[u], g.nodes[v]
    if not all(k in n for n in (a, b) for k in ("x", "y")):
        return None  # graph without node coordinates: tables only, no geometry
    return LineString([(a["x"], a["y"]), (b["x"], b["y"])])


_EDGE_COLUMNS = {"length", "routing_weight", "euclidean"}


def _edge_frame(g: nx.Graph, raster: CostRaster | None, crs, extra: dict | None = None):
    import geopandas as gpd

    rows, geoms = [], []
    for u, v, d in g.edges(data=True):
        key = (u, v) if extra is None or (u, v) in extra else (v, u)
        if extra is not None:
            ex = extra[key]
            u, v = key
        else:
            ex = {}
        rows.append(
            {
                "u": u,
                "v": v,
                "length_m": d.get("length"),
                "routing_weight": d.get("routing_weight"),
                "euclidean_m": d.get("euclidean"),
                **ex,
            }
        )
        geoms.append(_line(raster, g, u, v, d))
    return gpd.GeoDataFrame(rows, geometry=geoms, crs=crs)


def _node_frame(g: nx.Graph, crs):
    import geopandas as gpd
    from shapely.geometry import Point

    rows = []
    for n, d in g.nodes(data=True):
        rows.append(
            {
                "node": n,
                "kind": d.get("kind", ""),
                "supply_t_per_year": d.get("supply", 0.0),
                "terminals": ";".join(map(str, d.get("terminals", []))),
            }
        )
    return gpd.GeoDataFrame(
        rows, geometry=[Point(d["x"], d["y"]) for _, d in g.nodes(data=True)], crs=crs
    )


def export_results(
    out_dir: str | Path,
    candidate: CandidateNetwork | None = None,
    result: OptimisationResult | None = None,
    terminals: pd.DataFrame | None = None,
    extra_summary: dict[str, Any] | None = None,
    prefix: str = "",
) -> dict[str, str]:
    """Export a candidate network and/or an optimisation result.

    Files (``prefix`` prepended): ``network.gpkg`` (layers ``nodes``, ``candidate_edges``,
    ``initial_tree``, ``optimised_network`` with flows, diameters and costs,
    ``terminals``), ``optimised_edges.csv``, ``marginal_costs.csv``, ``candidate_graph.json``
    and ``summary.json``. Returns the written file paths.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raster = candidate.raster if candidate is not None else None
    crs = raster.crs if raster is not None else None
    gpkg = out / f"{prefix}network.gpkg"
    if gpkg.exists():
        gpkg.unlink()
    files: dict[str, str] = {}
    summary: dict[str, Any] = dict(extra_summary or {})
    if candidate is not None:
        g = candidate.graph
        _node_frame(g, crs).to_file(gpkg, layer="nodes", driver="GPKG")
        _edge_frame(g, raster, crs).to_file(gpkg, layer="candidate_edges", driver="GPKG")
        write_candidate_graph(candidate, out / f"{prefix}candidate_graph.json")
        files["candidate_graph"] = str(out / f"{prefix}candidate_graph.json")
        diag = dict(candidate.diagnostics)
        diag.pop("terminal_supply", None)
        summary["candidate"] = diag
    if terminals is not None and crs is not None:
        import geopandas as gpd

        snap = {}
        if candidate is not None:
            snap = {s["id"]: s for s in candidate.diagnostics["terminal_snapping"]}
        t = terminals.copy()
        for col in ("node", "x_snapped", "y_snapped", "distance_m", "relocated"):
            t[f"snap_{col}" if col != "node" else "node"] = [
                snap.get(i, {}).get(col) for i in t["id"]
            ]
        gpd.GeoDataFrame(t, geometry=gpd.points_from_xy(t["x"], t["y"]), crs=crs).to_file(
            gpkg, layer="terminals", driver="GPKG"
        )
        t.to_csv(out / f"{prefix}terminals.csv", index=False)
        files["terminals"] = str(out / f"{prefix}terminals.csv")
    if result is not None:
        ev = result.evaluation
        default = is_default_model(ev.cost_model)
        flow_col = "flow_t_per_year" if default else "flow"
        attrs = [a for a in model_attributes(ev.cost_model) if a not in _EDGE_COLUMNS]
        extra = {
            (e.u, e.v): {flow_col: e.flow}
            | ({"diameter_m": e.diameter} if ev.has_diameters else {})
            | {"cost": e.cost}
            | {a: result.final_tree.edges[e.u, e.v].get(a) for a in attrs}
            for e in ev.edges
        }
        fr = _edge_frame(result.final_tree, raster, crs, extra)
        fr.drop(columns="geometry").to_csv(out / f"{prefix}optimised_edges.csv", index=False)
        if crs is not None:  # geometries only when georeferenced
            fr.to_file(gpkg, layer="optimised_network", driver="GPKG")
            _edge_frame(result.initial_tree, raster, crs).to_file(
                gpkg, layer="initial_tree", driver="GPKG"
            )
        files["optimised_edges"] = str(out / f"{prefix}optimised_edges.csv")
        emitters = candidate.emitters() if candidate is not None else None
        mc = marginal_emitter_costs(
            result.final_tree, result.sink, ev.cost_model, ev.length_attribute, emitters=emitters
        )
        pd.DataFrame([vars(m) for m in mc]).rename(
            columns={
                "supply": "supply_t_per_year" if default else "supply",
                "cost": "marginal_cost",
                "cost_per_capacity": (
                    "marginal_cost_per_t_per_year" if default else "marginal_cost_per_unit_flow"
                ),
            }
        ).to_csv(out / f"{prefix}marginal_costs.csv", index=False)
        files["marginal_costs"] = str(out / f"{prefix}marginal_costs.csv")
        s = result.summary()
        summary["optimisation"] = s
        if default:
            summary["units"] = {
                "cost": ev.cost_model.currency,
                "length": "m",
                "flow": "t/yr",
                "diameter": "m",
                "marginal_cost_per_t_per_year": (
                    "investment cost per unit of annual transport capacity (not levelised)"
                ),
            }
        else:
            summary["units"] = {
                "cost": model_unit(ev.cost_model),
                "length": "m",
                "flow": model_flow_unit(ev.cost_model),
                "marginal_cost_per_unit_flow": "cost unit per flow unit (fixed topology)",
            } | ({"diameter": "m"} if ev.has_diameters else {})
    if gpkg.exists():
        files["geopackage"] = str(gpkg)
    to_json(summary, out / f"{prefix}summary.json")
    files["summary"] = str(out / f"{prefix}summary.json")
    return files
