"""Configuration, I/O, end-to-end workflow and command-line smoke tests."""

import json
import subprocess
import sys

import networkx as nx
import pandas as pd
import pytest
from pyproj import Transformer

from pipeline_routing.cli import main
from pipeline_routing.config import OptimisationConfig, config_from_dict, load_config
from pipeline_routing.flows import check_flow_conservation
from pipeline_routing.io import read_candidate_graph
from pipeline_routing.raster import save_cost_raster
from pipeline_routing.synthetic import synthetic_cost_raster, synthetic_terminals
from pipeline_routing.workflow import run_scenario, run_workflow


def test_config_parsing_and_validation(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text(
        '[cost]\nb = 44192.0\n[optimisation]\nmethod = "a"\nb_time_limit = "none"\n'
        '[routing]\nneighbours = 5\n[scenario]\nname = "x"\n'
    )
    cfg = load_config(p)
    assert cfg.cost.b == 44192.0 and cfg.optimisation.method == "a"
    assert cfg.optimisation.b_time_limit is None and cfg.routing.neighbours == 5
    with pytest.raises(ValueError, match="unknown key"):
        config_from_dict({"optimisation": {"methd": "a"}})
    with pytest.raises(ValueError):
        OptimisationConfig(method="b")
    with pytest.raises(ValueError):
        OptimisationConfig(b_max_evaluations=0)
    with pytest.raises(ValueError):
        OptimisationConfig(b_max_evaluations=1.5)
    with pytest.raises(ValueError):
        OptimisationConfig(initial_tree="straight")
    for p in (-0.1, 1.0, 1.5):
        with pytest.raises(ValueError):
            OptimisationConfig(multistart_perturbation=p)


def test_workflow_invariants_and_export(tmp_path):
    r = synthetic_cost_raster()
    t = synthetic_terminals(r)
    w = run_workflow(r, t, out_dir=tmp_path)
    res, cand = w.optimisation, w.candidate
    assert nx.is_tree(res.final_tree)
    check_flow_conservation(res.final_tree, res.evaluation.flows(), cand.sink)
    for e in res.evaluation.edges:
        assert (e.flow == 0) == (e.cost == 0)
    # routed lengths are the lengths of the exported geometries
    import geopandas as gpd

    g = gpd.read_file(tmp_path / "network.gpkg", layer="optimised_network")
    assert g.geometry.length.to_numpy() == pytest.approx(g["length_m"].to_numpy(), rel=1e-9)
    assert g["cost"].sum() == pytest.approx(res.final_cost, rel=1e-12)
    mc = pd.read_csv(tmp_path / "marginal_costs.csv")
    assert len(mc) == 12 and (mc["marginal_cost"] > 0).all()
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["optimisation"]["search_converged"] and "config" in s
    g2, sink = read_candidate_graph(tmp_path / "candidate_graph.json")
    assert sink == cand.sink and g2.number_of_edges() == cand.graph.number_of_edges()


def test_scenario_file(tmp_path):
    r = synthetic_cost_raster()
    t = synthetic_terminals(r)
    save_cost_raster(r, tmp_path / "cost.tif")
    tr = Transformer.from_crs(r.crs, "EPSG:4326", always_xy=True)
    lon, lat = tr.transform(t.x, t.y)
    rows = [
        dict(id=i, lon=a, lat=b, q=q) for i, a, b, q in zip(t.ids, lon, lat, t.supply, strict=True)
    ]
    pd.DataFrame(rows[:-1]).to_csv(tmp_path / "emitters.csv", index=False)
    pd.DataFrame([dict(rows[-1], x=t.x[-1], y=t.y[-1])]).to_csv(tmp_path / "sinks.csv", index=False)
    (tmp_path / "s.toml").write_text(
        '[scenario]\nname = "syn"\ncost_raster = "cost.tif"\nsink = "SINK"\n'
        '[scenario.emitters]\npath = "emitters.csv"\nid = "id"\nx = "lon"\ny = "lat"\n'
        'crs = "EPSG:4326"\nsupply = "q"\n'
        '[scenario.sinks]\npath = "sinks.csv"\nid = "id"\nx = "x"\ny = "y"\ncrs = "EPSG:3035"\n'
        '[optimisation]\nmethod = "a+b"\n'
    )
    direct = run_workflow(r, t)
    w = run_scenario(tmp_path / "s.toml", tmp_path / "out")
    assert w.optimisation.final_cost == pytest.approx(direct.optimisation.final_cost, rel=1e-9)
    assert (tmp_path / "out" / "terminals.csv").exists()
    # CLI on the same scenario, then optimise and evaluate the exported graph
    assert (
        main(["run", str(tmp_path / "s.toml"), "--out", str(tmp_path / "cli"), "--method", "a"])
        == 0
    )
    assert (
        main(
            [
                "optimise",
                str(tmp_path / "cli" / "candidate_graph.json"),
                "--out",
                str(tmp_path / "opt"),
                "--b-max-evaluations",
                "1000",
            ]
        )
        == 0
    )
    assert main(["candidate", str(tmp_path / "s.toml"), "--out", str(tmp_path / "cand")]) == 0


def test_cli_errors_and_evaluate(tmp_path, capsys):
    assert main(["run", str(tmp_path / "missing.toml"), "--out", str(tmp_path)]) == 2
    assert "error" in capsys.readouterr().err
    g = nx.Graph()
    g.add_node("s", supply=0.0)
    g.add_node("a", supply=1e6)
    g.add_edge("s", "a", length=10_000.0)
    data = nx.node_link_data(g, edges="edges")
    data["sink"] = "s"
    (tmp_path / "net.json").write_text(json.dumps(data))
    assert main(["evaluate", str(tmp_path / "net.json"), "--out", str(tmp_path / "ev.json")]) == 0
    ev = json.loads((tmp_path / "ev.json").read_text())
    assert ev["total_cost"] > 0 and ev["marginal_costs"][0]["cost"] == pytest.approx(
        ev["total_cost"]
    )


def test_cli_help_and_example_outside_repository(tmp_path):
    out = subprocess.run(
        [sys.executable, "-m", "pipeline_routing.cli", "--help"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert out.returncode == 0 and "example" in out.stdout
    out = subprocess.run(
        [sys.executable, "-m", "pipeline_routing.cli", "example", "--out", "ex", "--no-figures"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert out.returncode == 0, out.stderr
    s = json.loads((tmp_path / "ex" / "summary.json").read_text())
    assert s["multistart"]["final_cost"] <= s["a"]["final_cost"]
    assert s["a+b"]["final_cost"] <= s["a"]["final_cost"]


def test_regional_scenario(tmp_path):
    """Regional pre-assignment: every emitter in exactly one region, consistent totals."""
    from pipeline_routing.synthetic import synthetic_sinks

    r = synthetic_cost_raster()
    t = synthetic_terminals(r)
    save_cost_raster(r, tmp_path / "cost.tif")
    em = [dict(id=i, x=x, y=y, q=q) for i, x, y, q in zip(t.ids, t.x, t.y, t.supply, strict=True)]
    pd.DataFrame(em[:-1]).to_csv(tmp_path / "emitters.csv", index=False)
    sinks = synthetic_sinks(r)
    pd.DataFrame([dict(id=s, x=x, y=y) for s, x, y in sinks]).to_csv(
        tmp_path / "sinks.csv", index=False
    )
    ids = [s for s, _, _ in sinks]
    (tmp_path / "s.toml").write_text(
        '[scenario]\nname = "reg"\ncost_raster = "cost.tif"\n'
        f"regional_sinks = {json.dumps(ids)}\n"
        '[scenario.emitters]\npath = "emitters.csv"\nid = "id"\nx = "x"\ny = "y"\n'
        'crs = "EPSG:3035"\nsupply = "q"\n'
        '[scenario.sinks]\npath = "sinks.csv"\nid = "id"\nx = "x"\ny = "y"\ncrs = "EPSG:3035"\n'
    )
    res = run_scenario(tmp_path / "s.toml", tmp_path / "out")
    assigned = [e for g in res.clustering.groups.values() for e in g]
    assert sorted(assigned) == sorted(t.ids[:-1])
    assert res.total_cost == pytest.approx(
        sum(w.optimisation.final_cost for w in res.regions.values())
    )
    for sid, w in res.regions.items():
        assert w.candidate.terminal_nodes[sid] == w.candidate.sink
        assert (tmp_path / "out" / sid / "summary.json").exists()
    s = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert "not a global multi-sink optimum" in s["method"]
    assert main(["run", str(tmp_path / "s.toml"), "--out", str(tmp_path / "cli")]) == 0


def test_cli_optimise_graph_without_coordinates(tmp_path):
    """A plain node-link graph (no coordinates, no cells) can be optimised and evaluated."""
    data = {
        "directed": False,
        "multigraph": False,
        "graph": {},
        "sink": "S",
        "nodes": [
            {"id": "S", "supply": 0},
            {"id": "E1", "supply": 1.2e6},
            {"id": "E2", "supply": 0.8e6},
            {"id": "J", "supply": 0},
        ],
        "edges": [
            {"source": "S", "target": "J", "length": 42000},
            {"source": "J", "target": "E1", "length": 18000},
            {"source": "J", "target": "E2", "length": 25000},
            {"source": "E1", "target": "E2", "length": 30000},
        ],
    }
    p = tmp_path / "graph.json"
    p.write_text(json.dumps(data))
    with pytest.warns(UserWarning, match="using routed length"):  # no coordinates
        assert main(["optimise", str(p), "--out", str(tmp_path / "out")]) == 0
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["optimisation"]["initial_tree_weight"] == "length"
    tree, sink = read_candidate_graph(tmp_path / "out" / "final_tree.json")
    assert sink == "S" and tree.number_of_edges() == 3 and nx.is_tree(tree)
    edges = pd.read_csv(tmp_path / "out" / "optimised_edges.csv")
    assert (edges["flow_t_per_year"] > 0).sum() == 3
    out = tmp_path / "evaluation.json"
    assert main(["evaluate", str(tmp_path / "out" / "final_tree.json"), "--out", str(out)]) == 0
    ev = json.loads(out.read_text())
    assert ev["total_supply_t_per_year"] == pytest.approx(2.0e6)
    assert ev["total_cost"] == pytest.approx(edges["cost"].sum())


def test_version_is_consistent(capsys):
    import re
    import tomllib
    from importlib.metadata import version
    from pathlib import Path

    import pipeline_routing

    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    cff = re.search(r"^version: (\S+)$", (root / "CITATION.cff").read_text(), re.M).group(1)
    assert pipeline_routing.__version__ == project == cff == version("pipeline-routing")
    with pytest.raises(SystemExit):
        main(["--version"])
    assert capsys.readouterr().out.strip() == f"pipeline-routing {project}"
