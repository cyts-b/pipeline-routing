"""User-defined edge cost models: optimiser, evaluation, configuration and CLI."""

import json
import math

import networkx as nx
import pandas as pd
import pytest
from conftest import edge_set, graph_from_record
from pyproj import Transformer
from reference_search import reference_optimise

from pipeline_routing import (
    CostModel,
    CostModelError,
    EdgeCostModel,
    FunctionCostModel,
    OptimisationConfig,
    optimise_network,
)
from pipeline_routing.cli import main
from pipeline_routing.clustering import assign_emitters_to_sinks, euclidean_mst_cost
from pipeline_routing.config import config_from_dict
from pipeline_routing.cost import as_cost_model, cost_model_from_config
from pipeline_routing.evaluation import evaluate_network, marginal_emitter_costs, network_cost
from pipeline_routing.io import write_candidate_graph
from pipeline_routing.optimise import exhaustive_optimum
from pipeline_routing.raster import save_cost_raster
from pipeline_routing.synthetic import synthetic_cost_raster, synthetic_terminals
from pipeline_routing.workflow import run_scenario


# ------------------------------------------------------------------ example models
def power_law(flow, length, k, exponent):
    """Concave power law: k * length * flow**exponent."""
    return k * length * flow**exponent


def constructed_length(flow, length):
    """Minimum constructed length: every edge that carries flow costs its length."""
    return length


def nonlinear(flow, length, terrain, fixed, slope, beta):
    """Fixed plus power-law term, scaled by an edge attribute."""
    return length * terrain * (fixed + slope * flow**beta)


POWER = FunctionCostModel(power_law, {"k": 1e-3, "exponent": 0.6})
LENGTH_ONLY = FunctionCostModel(constructed_length, unit="m")
NONLINEAR = FunctionCostModel(
    nonlinear, {"fixed": 200.0, "slope": 0.5, "beta": 0.7}, attributes=["terrain"]
)
MODELS = {"power_law": POWER, "constructed_length": LENGTH_ONLY, "nonlinear": NONLINEAR}


def graph(rec):
    """Reference graph with a deterministic edge attribute ``terrain`` (1, 1.5 or 2)."""
    g = graph_from_record(rec)
    for k, (u, v) in enumerate(sorted(g.edges, key=lambda e: tuple(sorted(map(repr, e))))):
        g.edges[u, v]["terrain"] = 1.0 + 0.5 * (k % 3)
    return g


def _ref_cases():
    recs = json.loads(
        (__import__("pathlib").Path(__file__).parent / "data/reference_networks.json").read_text()
    )["networks"]
    for rec in recs:
        for name in MODELS:
            yield pytest.param(rec, name, id=f"{rec['name']}-{name}")


# ------------------------------------------------------------------ optimiser exactness
@pytest.mark.parametrize(("rec", "name"), list(_ref_cases()))
def test_custom_model_matches_independent_full_recomputation(rec, name):
    """57 cases: incremental A and B follow the same trajectory as a reference search that
    re-evaluates every candidate tree from scratch."""
    g, cm = graph(rec), MODELS[name]
    res = optimise_network(g, rec["sink"], cm)
    t_ref, c_ref, init_ref, st = reference_optimise(g, rec["sink"], cm, mst="euclidean")
    assert res.initial_cost == pytest.approx(init_ref, rel=1e-12)
    assert res.final_cost == pytest.approx(c_ref, rel=1e-12)
    assert edge_set(res.final_tree.edges) == edge_set(t_ref.edges)
    assert (res.a_moves + res.a_moves_in_b, res.b_moves) == (st["a"], st["b"])
    assert network_cost(res.final_tree, rec["sink"], cm) == pytest.approx(res.final_cost, rel=1e-12)


@pytest.mark.parametrize("name", list(MODELS))
def test_custom_model_strategies_on_larger_graphs(reference_networks_b, name):
    cm = MODELS[name]
    for rec in reference_networks_b:
        g = graph(rec)
        a = optimise_network(g, rec["sink"], cm, OptimisationConfig(method="a"))
        ab = optimise_network(g, rec["sink"], cm)
        grow = optimise_network(g, rec["sink"], cm, OptimisationConfig(b_neighbourhood="growing"))
        ms = optimise_network(
            g, rec["sink"], cm, OptimisationConfig(method="multistart", multistart_starts=6)
        )
        for r in (a, ab, grow, ms):
            assert nx.is_tree(r.final_tree) and r.search_converged
            full = network_cost(r.final_tree, rec["sink"], cm)
            assert full == pytest.approx(r.final_cost, rel=1e-12)
        assert ab.final_cost <= a.final_cost * (1 + 1e-12)
        assert ms.final_cost <= a.final_cost * (1 + 1e-12)
        assert ms.starts[0].final_cost == a.final_cost


@pytest.mark.parametrize("name", list(MODELS))
def test_custom_model_heuristic_against_exhaustive_optimum(reference_networks, name):
    cm = MODELS[name]
    gaps = []
    for rec in reference_networks:
        if "exhaustive" not in rec["expected"]:
            continue
        g = graph(rec)
        c, t, _ = exhaustive_optimum(g, rec["sink"], cm)
        assert network_cost(t, rec["sink"], cm) == pytest.approx(c, rel=1e-12)
        res = optimise_network(g, rec["sink"], cm)
        assert res.final_cost >= c * (1 - 1e-12)
        ms = optimise_network(
            g, rec["sink"], cm, OptimisationConfig(method="multistart", multistart_starts=20)
        )
        gaps.append(min(res.final_cost, ms.final_cost) / c - 1)
    # the heuristics are not exact in general; on these 15 graphs they reach the optimum
    assert len(gaps) == 15
    assert max(gaps) < 1e-9


def test_constructed_length_equals_mst_when_every_node_is_a_source(reference_networks):
    """With supply at every node, the minimum constructed length is the minimum spanning
    tree length."""
    for rec in reference_networks[:15]:
        g = graph(rec)
        for n in g.nodes:
            if n != rec["sink"]:
                g.nodes[n]["supply"] = 1.0 + g.nodes[n]["supply"]
        mst = nx.minimum_spanning_tree(g, weight="length").size(weight="length")
        c, _, _ = exhaustive_optimum(g, rec["sink"], LENGTH_ONLY)
        res = optimise_network(g, rec["sink"], LENGTH_ONLY)
        assert c == pytest.approx(mst, rel=1e-12)
        assert res.final_cost == pytest.approx(mst, rel=1e-12)
        assert res.evaluation.built_length == pytest.approx(res.final_cost, rel=1e-12)


def test_function_model_reproducing_the_default_matches_cost_model(reference_networks_b):
    cm = CostModel()

    def same(flow, length):
        return cm.edge_cost(flow, length)

    rec = reference_networks_b[2]
    g = graph_from_record(rec)
    a = optimise_network(g, rec["sink"])
    b = optimise_network(g, rec["sink"], same)
    assert b.final_cost == pytest.approx(a.final_cost, rel=1e-12)
    assert edge_set(a.final_tree.edges) == edge_set(b.final_tree.edges)
    assert all(e.diameter is None for e in b.evaluation.edges)


# ------------------------------------------------------------------ evaluation and outputs
def test_evaluation_marginal_costs_and_diameters(reference_networks_b):
    rec = reference_networks_b[0]
    g = graph(rec)
    res = optimise_network(g, rec["sink"], NONLINEAR)
    ev = evaluate_network(res.final_tree, rec["sink"], NONLINEAR)
    assert not ev.has_diameters
    for e in ev.edges:
        assert (e.flow == 0) == (e.cost == 0)
        if e.flow > 0:
            t = g.edges[e.u, e.v]["terrain"]
            assert e.cost == pytest.approx(nonlinear(e.flow, e.length, t, 200.0, 0.5, 0.7))
    mc = marginal_emitter_costs(res.final_tree, rec["sink"], NONLINEAR)
    for m in mc[:5]:
        work = res.final_tree.copy()
        work.nodes[m.node]["supply"] = 0.0
        expected = res.final_cost - network_cost(work, rec["sink"], NONLINEAR)
        assert m.cost == pytest.approx(expected, rel=1e-9, abs=1e-6)

    class Pipe(EdgeCostModel):
        unit = "EUR"

        def edge_cost(self, flow, length, attrs):
            return length * (1 + self.diameter(flow))

        def diameter(self, flow):
            return math.sqrt(flow) / 1000

    ev2 = evaluate_network(res.final_tree, rec["sink"], Pipe())
    assert ev2.has_diameters
    assert all((e.diameter == 0) == (e.flow == 0) for e in ev2.edges)


class Broken(EdgeCostModel):
    def __init__(self, value):
        self.value = value

    def edge_cost(self, flow, length, attrs):
        return self.value


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf"), "x", None])
def test_invalid_cost_values_are_rejected(reference_networks, value):
    rec = reference_networks[0]
    with pytest.raises(CostModelError, match="for edge"):
        optimise_network(graph(rec), rec["sink"], Broken(value))
    tree = nx.minimum_spanning_tree(graph(rec), weight="length")
    with pytest.raises(CostModelError):
        network_cost(tree, rec["sink"], Broken(value))


def test_model_definition_errors(reference_networks):
    rec = reference_networks[0]
    g = graph_from_record(rec)  # no terrain attribute
    with pytest.raises(CostModelError, match="lacks attribute"):
        optimise_network(g, rec["sink"], NONLINEAR)
    with pytest.raises(CostModelError, match="cannot be called"):
        FunctionCostModel(power_law, {"k": 1.0})  # missing exponent
    with pytest.raises(CostModelError, match="cannot be called"):
        FunctionCostModel(power_law, {"k": 1.0, "exponent": 0.6, "c": 2})
    with pytest.raises(CostModelError, match="more than once"):
        FunctionCostModel(nonlinear, {"terrain": 1.0}, attributes=["terrain"])
    with pytest.raises(CostModelError, match="not callable"):
        FunctionCostModel(3.0)
    with pytest.raises(CostModelError, match="not a cost model"):
        as_cost_model(3.0)
    assert as_cost_model(None) == CostModel()
    assert isinstance(as_cost_model(constructed_length), FunctionCostModel)


# ------------------------------------------------------------------ configuration
COSTS_PY = '''
def power_law(flow, length, k, exponent):
    return k * length * flow**exponent


class Tariff:
    """Class model: constructor parameters, cost per length and flow tier."""

    unit = "EUR"

    def __init__(self, per_m, tiers):
        self.per_m = per_m
        self.tiers = tiers

    def edge_cost(self, flow, length, attrs):
        n = sum(flow > t for t in self.tiers)
        return self.per_m * length * (1 + n)


MODEL = Tariff(2.0, [1e5])
'''


def test_cost_configuration(tmp_path):
    (tmp_path / "costs.py").write_text(COSTS_PY)
    cfg = config_from_dict(
        {
            "cost": {
                "model": "costs.py:power_law",
                "parameters": {"k": 2.0, "exponent": 0.6},
                "unit": "EUR",
            }
        },
        base_dir=tmp_path,
    )
    assert cfg.cost.edge_cost(100.0, 10.0, {}) == pytest.approx(2.0 * 10 * 100**0.6)
    assert cfg.to_dict()["cost"]["parameters"] == {"k": 2.0, "exponent": 0.6}
    tariff = cost_model_from_config(
        {"model": "costs.py:Tariff", "parameters": {"per_m": 3.0, "tiers": [10.0]}}, tmp_path
    )
    assert tariff.edge_cost(20.0, 1.0, {}) == 6.0 and tariff.unit == "EUR"
    obj = cost_model_from_config({"model": f"{tmp_path / 'costs.py'}:MODEL"})
    assert obj.per_m == 2.0
    assert isinstance(cost_model_from_config({"b": 44_192.0}), CostModel)
    bad = [
        ({"model": "costs.py"}, "module:name"),
        ({"model": "missing.py:f"}, "not found"),
        ({"model": "costs.py:nothing"}, "no attribute"),
        ({"model": "no_such_module_xyz:f"}, "cannot import"),
        ({"model": "costs.py:power_law", "parameters": {"k": 1.0}}, "cannot be called"),
        ({"model": "costs.py:power_law", "k": 1.0}, "unknown key"),
        ({"model": "costs.py:power_law", "parameters": 3}, "must be a table"),
        ({"model": "costs.py:Tariff", "parameters": {"per_m": 1.0}}, "cannot create"),
        ({"model": "costs.py:MODEL", "parameters": {"a": 1}}, "model object"),
        ({"model": 3}, "must be a string"),
        ({"model": "costs.py:power_law", "attributes": "terrain"}, "list"),
        ({"parameters": {"k": 1.0}}, "require a 'model'"),
    ]
    for table, msg in bad:
        with pytest.raises(CostModelError, match=msg):
            cost_model_from_config(table, tmp_path)
    with pytest.raises(ValueError, match="unknown key"):
        cost_model_from_config({"alpha": 1.0})


def test_regional_clustering_with_custom_model():
    em = [("e1", 0.0, 0.0, 10.0), ("e2", 1000.0, 0.0, 20.0), ("e3", 5000.0, 0.0, 5.0)]
    sinks = [("s1", 0.0, 500.0), ("s2", 6000.0, 0.0)]
    r = assign_emitters_to_sinks(em, sinks, POWER)
    total = sum(
        euclidean_mst_cost([e for e in em if e[0] in r.groups[s[0]]], s, POWER) for s in sinks
    )
    assert r.objective == pytest.approx(total)
    with pytest.raises(CostModelError, match="edge attributes"):
        assign_emitters_to_sinks(em, sinks, NONLINEAR)


# ------------------------------------------------------------------ CLI and workflow
def test_cli_with_custom_model(tmp_path, reference_networks_b):
    rec = reference_networks_b[1]
    g = graph(rec)
    write_candidate_graph(g, tmp_path / "graph.json", rec["sink"])
    (tmp_path / "costs.py").write_text(
        "def nonlinear(flow, length, terrain, fixed, slope, beta):\n"
        "    return length * terrain * (fixed + slope * flow**beta)\n"
    )
    (tmp_path / "model.toml").write_text(
        '[cost]\nmodel = "costs.py:nonlinear"\nattributes = ["terrain"]\nunit = "EUR"\n'
        'flow_unit = "t/yr"\n[cost.parameters]\nfixed = 200.0\nslope = 0.5\nbeta = 0.7\n'
    )
    out = tmp_path / "opt"
    args = ["optimise", str(tmp_path / "graph.json"), "--out", str(out)]
    assert main([*args, "--config", str(tmp_path / "model.toml")]) == 0
    direct = optimise_network(g, rec["sink"], NONLINEAR)
    s = json.loads((out / "summary.json").read_text())
    assert s["optimisation"]["final_cost"] == pytest.approx(direct.final_cost, rel=1e-12)
    assert s["units"]["cost"] == "EUR" and s["units"]["flow"] == "t/yr"
    assert "diameter" not in s["units"]
    assert s["config"]["cost"]["model"] == "costs.py:nonlinear"
    e = pd.read_csv(out / "optimised_edges.csv")
    assert {"flow", "cost", "terrain"} <= set(e.columns) and "diameter_m" not in e.columns
    assert e["cost"].sum() == pytest.approx(direct.final_cost, rel=1e-12)
    mc = pd.read_csv(out / "marginal_costs.csv")
    assert "marginal_cost_per_unit_flow" in mc.columns
    ev_out = tmp_path / "ev.json"
    assert (
        main(
            [
                "evaluate",
                str(out / "final_tree.json"),
                "--config",
                str(tmp_path / "model.toml"),
                "--out",
                str(ev_out),
            ]
        )
        == 0
    )
    ev = json.loads(ev_out.read_text())
    assert ev["total_cost"] == pytest.approx(direct.final_cost, rel=1e-12)
    assert ev["edges"][0]["diameter"] is None


def test_scenario_with_custom_model_and_plot(tmp_path):
    """Raster workflow: the cost model uses the routing weight of the candidate edges."""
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
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "weighted.py").write_text(
        "def weighted(flow, length, routing_weight, price, exponent):\n"
        "    return price * routing_weight * flow**exponent\n"
    )
    (tmp_path / "s.toml").write_text(
        '[scenario]\nname = "syn"\ncost_raster = "cost.tif"\nsink = "SINK"\n'
        '[scenario.emitters]\npath = "emitters.csv"\nid = "id"\nx = "lon"\ny = "lat"\n'
        'crs = "EPSG:4326"\nsupply = "q"\n'
        '[scenario.sinks]\npath = "sinks.csv"\nid = "id"\nx = "x"\ny = "y"\ncrs = "EPSG:3035"\n'
        '[cost]\nmodel = "models/weighted.py:weighted"\nattributes = ["routing_weight"]\n'
        "[cost.parameters]\nprice = 0.01\nexponent = 0.6\n"
    )
    w = run_scenario(tmp_path / "s.toml", tmp_path / "out")
    res = w.optimisation
    cm = FunctionCostModel(
        lambda flow, length, routing_weight: 0.01 * routing_weight * flow**0.6,
        attributes=["routing_weight"],
    )
    assert network_cost(res.final_tree, res.sink, cm) == pytest.approx(res.final_cost, rel=1e-12)
    assert main(["run", str(tmp_path / "s.toml"), "--out", str(tmp_path / "cli"), "--figures"]) == 0
    assert (tmp_path / "cli" / "fig_optimised_network.png").exists()
