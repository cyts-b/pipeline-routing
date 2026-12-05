"""Flow assignment, conservation and marginal costs."""

import random

import networkx as nx
import pytest

from pipeline_routing.cost import CostModel
from pipeline_routing.evaluation import evaluate_network, marginal_emitter_costs, network_cost
from pipeline_routing.flows import FlowError, check_flow_conservation, tree_flows


def tree_from(edges, supplies):
    t = nx.Graph()
    for n, q in supplies.items():
        t.add_node(n, supply=q)
    for u, v, ln in edges:
        t.add_edge(u, v, length=ln)
    return t


def star_with_junction():
    # s - j - {e1, e2}; s - e3; j2 is a junction-only branch below j
    sup = {"s": 0.0, "j": 0.0, "e1": 1.0, "e2": 2.0, "e3": 3.0, "j2": 0.0, "j3": 0.0}
    edges = [
        ("s", "j", 1000),
        ("s", "e3", 1000),
        ("j", "e1", 1000),
        ("j", "e2", 1000),
        ("j", "j2", 1000),
        ("j2", "j3", 1000),
    ]
    return tree_from(edges, sup)


def test_analytical_flows():
    t = star_with_junction()
    f = tree_flows(t, "s")
    assert f[("j", "s")] == 3.0
    assert f[("e3", "s")] == 3.0
    assert f[("e1", "j")] == 1.0 and f[("e2", "j")] == 2.0
    check_flow_conservation(t, f, "s")


def test_junction_only_branch_is_exactly_zero_and_costs_nothing():
    t = star_with_junction()
    f = tree_flows(t, "s")
    assert f[("j2", "j")] == 0.0 and f[("j3", "j2")] == 0.0
    ev = evaluate_network(t, "s")
    for e in ev.edges:
        if e.u in ("j2", "j3"):
            assert e.cost == 0.0 and e.diameter == 0.0
    assert ev.built_length == 4000 and ev.tree_length == 6000


def test_explicit_sink_demand_accepted_when_balanced():
    t = star_with_junction()
    t.nodes["s"]["supply"] = -6.0
    assert tree_flows(t, "s")[("j", "s")] == 3.0


def test_unbalanced_sink_demand_rejected():
    t = star_with_junction()
    t.nodes["s"]["supply"] = -5.0
    with pytest.raises(FlowError, match="unbalanced"):
        tree_flows(t, "s")


def test_negative_supply_rejected():
    t = star_with_junction()
    t.nodes["e1"]["supply"] = -1.0
    with pytest.raises(FlowError, match="negative"):
        tree_flows(t, "s")


def test_non_finite_supply_rejected():
    t = star_with_junction()
    t.nodes["e1"]["supply"] = float("nan")
    with pytest.raises(FlowError):
        tree_flows(t, "s")


def test_disconnected_and_cyclic_rejected():
    t = star_with_junction()
    t.remove_edge("s", "e3")
    with pytest.raises(FlowError, match="disconnected"):
        tree_flows(t, "s")
    t = star_with_junction()
    t.add_edge("e1", "e2", length=1.0)
    with pytest.raises(FlowError, match="cycles"):
        tree_flows(t, "s")
    with pytest.raises(FlowError, match="sink"):
        tree_flows(star_with_junction(), "missing")


def test_tiny_positive_supply_survives_large_total():
    # 1e-9 t/yr beside 1e9 t/yr: ratio 1e-18, below double precision resolution of the total
    sup = {"s": 0.0, "big": 1e9, "j": 0.0, "tiny": 1e-9}
    t = tree_from([("s", "big", 1000), ("big", "j", 1000), ("j", "tiny", 1000)], sup)
    f = tree_flows(t, "s")
    assert f[("tiny", "j")] == 1e-9
    assert f[("j", "big")] == 1e-9
    ev = evaluate_network(t, "s")
    small = [e for e in ev.edges if e.u in ("tiny", "j")]
    assert all(e.cost > 0 for e in small)  # the branch is genuinely built


def test_large_dynamic_range_random_non_integer_supplies():
    rng = random.Random(7)
    t = nx.random_labeled_tree(200, seed=3)
    for n in t.nodes:
        t.nodes[n]["supply"] = 0.0 if rng.random() < 0.4 else 10 ** rng.uniform(-6, 8)
    t.nodes[0]["supply"] = 0.0
    for u, v in t.edges:
        t.edges[u, v]["length"] = rng.uniform(100, 5000)
    f = tree_flows(t, 0)
    check_flow_conservation(t, f, 0)
    # zero flow exactly where the subtree has no supply
    for (u, v), q in f.items():
        sub = nx.node_connected_component(t.subgraph(set(t) - {v}), u)
        has_supply = any(t.nodes[n]["supply"] > 0 for n in sub)
        assert (q > 0) == has_supply
        if not has_supply:
            assert q == 0.0


def test_coincident_emitters_and_marginal_costs():
    # two emitters share node "a" (e.g. same raster cell)
    sup = {"s": 0.0, "a": 3.0e6, "b": 1.0e6}
    t = tree_from([("s", "a", 10_000), ("a", "b", 5_000)], sup)
    cm = CostModel()
    em = {"a1": ("a", 1.0e6), "a2": ("a", 2.0e6), "b": ("b", 1.0e6)}
    mc = {m.emitter: m for m in marginal_emitter_costs(t, "s", cm, emitters=em)}
    base = network_cost(t, "s", cm)
    # removing b: the a-b branch carries nothing and costs nothing
    exp_b = base - cm.edge_cost(3.0e6, 10_000)
    assert mc["b"].cost == pytest.approx(exp_b, rel=1e-12)
    exp_a1 = base - (cm.edge_cost(3.0e6, 10_000) + cm.edge_cost(1.0e6, 5_000))
    assert mc["a1"].cost == pytest.approx(exp_a1, rel=1e-12)
    assert mc["a1"].cost_per_capacity == pytest.approx(exp_a1 / 1.0e6)
    # default: one emitter per positive node
    mc2 = marginal_emitter_costs(t, "s", cm)
    assert {m.emitter for m in mc2} == {"a", "b"}


def test_marginal_cost_inconsistent_emitters_rejected():
    t = tree_from([("s", "a", 1000)], {"s": 0.0, "a": 1.0})
    with pytest.raises(ValueError):
        marginal_emitter_costs(t, "s", emitters={"x": ("a", 2.0)})


def test_conservation_check_detects_errors():
    t = star_with_junction()
    f = tree_flows(t, "s")
    f[("j", "s")] = 2.5
    with pytest.raises(FlowError):
        check_flow_conservation(t, f, "s")
