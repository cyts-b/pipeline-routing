"""Network optimisation: reference values, independent full recomputation, exact enumeration."""

import math

import networkx as nx
import pytest
from conftest import edge_set, graph_from_record
from reference_search import reference_optimise

from pipeline_routing.config import OptimisationConfig
from pipeline_routing.cost import CostModel
from pipeline_routing.evaluation import evaluate_network, network_cost
from pipeline_routing.flows import FlowError, check_flow_conservation
from pipeline_routing.optimise import (
    _independent,
    exhaustive_optimum,
    initial_spanning_tree,
    optimise_network,
)

REL = 1e-9


LENGTH_START = OptimisationConfig(initial_tree="length")


def test_routed_length_start_matches_reference_values(reference_networks):
    """Reference values of A+B from the routed-length minimum spanning tree."""
    for rec in reference_networks:
        g = graph_from_record(rec)
        exp = rec["expected"]["default_search"]
        res = optimise_network(g, rec["sink"], config=LENGTH_START)
        assert res.initial_tree_weight == "length"
        assert edge_set(res.final_tree.edges) == edge_set(exp["edges"]), rec["name"]
        assert res.final_cost == pytest.approx(exp["final_cost"], rel=REL)
        assert res.initial_cost == pytest.approx(exp["initial_cost"], rel=REL)
        assert (res.a_moves, res.b_moves) == (exp["a_moves"], exp["b_moves"])
        assert res.search_converged and res.stop_reason_b == "converged"


def test_exhaustive_enumeration_and_heuristic_gap(reference_networks):
    gaps = []
    for rec in reference_networks:
        if "exhaustive" not in rec["expected"]:
            continue
        g = graph_from_record(rec)
        ex = rec["expected"]["exhaustive"]
        c, t, n = exhaustive_optimum(g, rec["sink"])
        assert n == ex["n_trees"] == rec["n_spanning_trees"]
        assert c == pytest.approx(ex["b_441912"]["cost"], rel=REL)
        c44, _, _ = exhaustive_optimum(g, rec["sink"], CostModel(b=44_192.0))
        assert c44 == pytest.approx(ex["b_44192"]["cost"], rel=REL)
        res = optimise_network(g, rec["sink"])
        assert res.final_cost >= c * (1 - 1e-12)
        gaps.append(res.final_cost / c - 1)
    # the heuristic is not exact; on these 15 graphs it is optimal in 14 with gap < 0.3 %
    assert sum(gp < 1e-12 for gp in gaps) >= 14
    assert max(gaps) < 0.003


def test_independent_cost_evaluation_of_reference_trees(reference_networks):
    cm = CostModel(b=44_192.0)
    n = 0
    for rec in reference_networks:
        for ref in rec["expected"].get("independent_cost_b_44192", []):
            g = graph_from_record(rec)
            t = g.edge_subgraph([tuple(e) for e in ref["edges"]]).copy()
            ev = evaluate_network(t, rec["sink"], cm)
            assert ev.total_cost == pytest.approx(ref["cost"], rel=REL)
            flows = {frozenset(k): q for k, q in ev.flows().items()}
            for k, q in ref["flows"].items():
                u, v = map(int, k.split("-"))
                assert flows[frozenset((u, v))] == pytest.approx(q, rel=1e-12, abs=0)
            n += 1
    assert n >= 30


def test_algorithm_b_reference_instances(reference_networks_b):
    for rec in reference_networks_b:
        g = graph_from_record(rec)
        exp = rec["expected"]
        res = optimise_network(g, rec["sink"], config=LENGTH_START)
        assert res.cost_after_a == pytest.approx(exp["cost_after_a"], rel=REL)
        assert res.final_cost == pytest.approx(exp["final_cost"], rel=REL)
        assert (res.a_moves, res.b_moves, res.a_moves_in_b) == (
            exp["a_moves"],
            exp["b_moves"],
            exp["a_moves_in_b"],
        )
        assert res.b_gain > 0 and res.search_converged


VARIANTS = {
    "default": ({}, {"mst": "euclidean"}),
    "hop_paths": ({"b_path_weight": "hop"}, {"b_paths": "hop", "mst": "euclidean"}),
    "growing": (
        {"b_neighbourhood": "growing", "b_max_radius": 6},
        {"rule": "growing", "mst": "euclidean"},
    ),
    "coefficient_44192": ({}, {"mst": "euclidean"}),
    "length_initial_tree": ({"initial_tree": "length"}, {"mst": "length"}),
    "unit_initial_tree": ({"initial_tree": "unit"}, {"mst": "unit"}),
}


def _cases():
    import json
    from pathlib import Path

    recs = json.loads((Path(__file__).parent / "data/reference_networks.json").read_text())[
        "networks"
    ]
    for rec in recs:
        for name in VARIANTS:
            for skip in (False, True):
                yield pytest.param(
                    rec, name, skip, id=f"{rec['name']}-{name}-{'skip' if skip else 'full'}"
                )


@pytest.mark.parametrize(("rec", "name", "skip"), list(_cases()))
def test_incremental_equals_full_recomputation(rec, name, skip):
    """228 cases: 19 graphs x 6 variants x redundant-tree skip on/off."""
    g = graph_from_record(rec)
    cfg_kw, ref_kw = VARIANTS[name]
    cm = CostModel(b=44_192.0) if name == "coefficient_44192" else CostModel()
    res = optimise_network(g, rec["sink"], cm, OptimisationConfig(b_skip_redundant=skip, **cfg_kw))
    t_ref, c_ref, init_ref, st = reference_optimise(g, rec["sink"], cm, **ref_kw)
    assert res.initial_cost == pytest.approx(init_ref, rel=1e-12)
    assert res.final_cost == pytest.approx(c_ref, rel=1e-12)
    assert edge_set(res.final_tree.edges) == edge_set(t_ref.edges)
    assert (res.a_moves + res.a_moves_in_b, res.b_moves) == (st["a"], st["b"])
    # incremental objective equals an independent full evaluation of the returned tree
    assert network_cost(res.final_tree, rec["sink"], cm) == pytest.approx(res.final_cost, rel=1e-12)


def test_first_improvement_matches_reference(reference_networks):
    for rec in reference_networks[:10]:
        g = graph_from_record(rec)
        res = optimise_network(
            g, rec["sink"], config=OptimisationConfig(strategy="first", initial_tree="length")
        )
        t_ref, c_ref, _, _ = reference_optimise(g, rec["sink"], CostModel(), strategy="first")
        assert res.final_cost == pytest.approx(c_ref, rel=1e-12)
        assert edge_set(res.final_tree.edges) == edge_set(t_ref.edges)


def test_algorithm_b_instances_match_full_recomputation(reference_networks_b):
    for rec in reference_networks_b[:2]:
        g = graph_from_record(rec)
        res = optimise_network(
            g, rec["sink"], config=OptimisationConfig(b_skip_redundant=False, initial_tree="length")
        )
        t_ref, c_ref, _, st = reference_optimise(g, rec["sink"], CostModel())
        assert res.final_cost == pytest.approx(c_ref, rel=1e-12)
        assert edge_set(res.final_tree.edges) == edge_set(t_ref.edges)
        assert res.b_moves == st["b"] >= 1


def test_result_invariants(reference_networks_b):
    rec = reference_networks_b[-1]
    g = graph_from_record(rec)
    res = optimise_network(g, rec["sink"])
    t = res.final_tree
    assert nx.is_tree(t) and set(t.nodes) == set(g.nodes)
    ev = res.evaluation
    check_flow_conservation(t, ev.flows(), rec["sink"])
    for e in ev.edges:
        assert (e.cost == 0.0) == (e.flow == 0.0)
    assert ev.total_cost == pytest.approx(res.final_cost, rel=1e-12)
    # costs never increase along the search history
    costs = [h["cost"] for h in res.history]
    assert all(b <= a for a, b in zip(costs, costs[1:], strict=False))
    assert res.final_cost <= res.cost_after_a <= res.initial_cost


def test_gf2_independence_against_brute_force():
    import itertools
    import random

    rng = random.Random(1)
    for _ in range(2000):
        k = rng.randint(1, 6)
        vecs = [rng.randint(0, 63) for _ in range(k)]
        brute = all(
            (lambda s: s != 0)(__import__("functools").reduce(lambda a, b: a ^ b, sub, 0))
            for r in range(1, k + 1)
            for sub in itertools.combinations(vecs, r)
        )
        assert _independent(vecs) == brute


def test_budget_termination_returns_valid_tree(reference_networks_b):
    rec = reference_networks_b[-1]
    g = graph_from_record(rec)
    full = optimise_network(g, rec["sink"])
    # initial A stage truncated: B is not run, convergence is not claimed
    r = optimise_network(g, rec["sink"], config=OptimisationConfig(a_max_evaluations=500))
    assert r.stop_reason_a == "evaluation_limit" and not r.a_converged
    assert r.stop_reason_b == "not_run_a_not_converged" and not r.search_converged
    assert nx.is_tree(r.final_tree)
    assert r.final_cost <= r.initial_cost
    assert r.evaluations_a == 500
    assert network_cost(r.final_tree, rec["sink"]) == pytest.approx(r.final_cost, rel=1e-12)
    # B stage truncated by evaluations
    r = optimise_network(g, rec["sink"], config=OptimisationConfig(b_max_evaluations=1000))
    assert r.a_converged and r.stop_reason_b == "evaluation_limit" and not r.search_converged
    assert r.evaluations_b == 1000
    assert full.final_cost <= r.final_cost * (1 + 1e-12)
    assert nx.is_tree(r.final_tree)
    # time limit
    r = optimise_network(g, rec["sink"], config=OptimisationConfig(b_time_limit=1e-6))
    assert r.stop_reason_b in ("time_limit", "converged")


def test_trees_per_path_cap_reported(reference_networks_b):
    rec = reference_networks_b[0]
    g = graph_from_record(rec)
    r = optimise_network(g, rec["sink"], config=OptimisationConfig(b_max_trees_per_path=2))
    assert r.enumeration_truncated and r.truncated_paths > 0
    assert not r.search_converged
    assert r.stop_reason_b == "no_improvement_enumeration_truncated"


def test_evaluation_limited_search_is_deterministic(reference_networks_b):
    rec = reference_networks_b[-1]
    g = graph_from_record(rec)
    cfg = OptimisationConfig(b_max_evaluations=5000)
    r1 = optimise_network(g, rec["sink"], config=cfg)
    # relabelled insertion order gives the same result (canonical ordering)
    h = nx.Graph()
    h.add_nodes_from(reversed(list(g.nodes(data=True))))
    h.add_edges_from(reversed(list(g.edges(data=True))))
    r2 = optimise_network(h, rec["sink"], config=cfg)
    assert r1.final_cost == r2.final_cost
    assert edge_set(r1.final_tree.edges) == edge_set(r2.final_tree.edges)
    assert r1.evaluations == r2.evaluations


def test_multistart_reproducible_and_no_worse(reference_networks_b):
    for rec in reference_networks_b:
        g = graph_from_record(rec)
        cfg = OptimisationConfig(
            method="multistart", multistart_starts=6, multistart_seed=3, multistart_time_limit=None
        )
        r1 = optimise_network(g, rec["sink"], config=cfg)
        r2 = optimise_network(g, rec["sink"], config=cfg)
        a = optimise_network(g, rec["sink"], config=OptimisationConfig(method="a"))
        assert r1.final_cost == r2.final_cost
        assert edge_set(r1.final_tree.edges) == edge_set(r2.final_tree.edges)
        assert r1.final_cost <= a.final_cost
        assert r1.cost_after_a == a.final_cost
        assert len(r1.starts) == 6 and r1.starts[0].final_cost == a.final_cost
        # ties within the acceptance tolerance keep the earlier start
        assert min(s.final_cost for s in r1.starts) >= r1.final_cost * (1 - 1e-12)
        # all starts evaluated with the unperturbed objective
        assert network_cost(r1.final_tree, rec["sink"]) == pytest.approx(r1.final_cost, rel=1e-12)


def test_multistart_budget(reference_networks_b):
    rec = reference_networks_b[-1]
    g = graph_from_record(rec)
    r = optimise_network(
        g,
        rec["sink"],
        config=OptimisationConfig(
            method="multistart", multistart_starts=50, multistart_max_evaluations=3000
        ),
    )
    assert r.stop_reason_multistart == "evaluation_limit"
    assert not r.search_converged
    assert r.evaluations_multistart == 3000


def test_initial_tree_weights(reference_networks):
    g = graph_from_record(reference_networks[0])
    for w in ("length", "euclidean", "unit", "routing_weight"):
        t = initial_spanning_tree(g, w)
        assert nx.is_tree(t) and set(t) == set(g)
    t = initial_spanning_tree(g, "length")
    m = nx.minimum_spanning_tree(g, weight="length")
    assert math.isclose(t.size("length"), m.size("length"))


def test_disconnected_candidate_graph_diagnostic():
    g = nx.Graph()
    g.add_node(0, supply=0.0)
    g.add_node(1, supply=1.0)
    g.add_node(2, supply=1.0)
    g.add_edge(0, 1, length=10.0)
    with pytest.raises(FlowError, match="disconnected"):
        optimise_network(g, 0)


def test_zero_flow_branch_regression():
    """Random non-integer supplies with junction-only branches: zero flow must cost nothing.

    A tree rooted elsewhere than at the sink and flows obtained by subtraction leave rounding
    residues on such branches; the package roots at the sink and sums directly.
    """
    import random

    rng = random.Random(11)
    for trial in range(30):
        g = nx.random_labeled_tree(40, seed=trial)
        for n in g.nodes:
            g.nodes[n]["supply"] = 0.0 if rng.random() < 0.5 else rng.lognormvariate(12, 2)
            g.nodes[n]["x"], g.nodes[n]["y"] = rng.random() * 1e5, rng.random() * 1e5
        g.nodes[0]["supply"] = 0.0
        # add chords so the optimiser has choices
        nodes = list(g.nodes)
        for _ in range(20):
            u, v = rng.sample(nodes, 2)
            g.add_edge(u, v)
        for u, v in g.edges:
            g.edges[u, v]["length"] = math.hypot(
                g.nodes[u]["x"] - g.nodes[v]["x"], g.nodes[u]["y"] - g.nodes[v]["y"]
            ) * rng.uniform(1, 1.3)
        res = optimise_network(g, 0, config=OptimisationConfig(b_max_evaluations=20000))
        ev = res.evaluation
        for e in ev.edges:
            assert (e.flow == 0.0) == (e.cost == 0.0)
        assert ev.total_cost == pytest.approx(res.final_cost, rel=1e-12)
        check_flow_conservation(res.final_tree, ev.flows(), 0)


def test_default_initialisation_and_perturbation():
    cfg = OptimisationConfig()
    assert cfg.initial_tree == "euclidean" and cfg.multistart_perturbation == 0.5
    assert cfg.b_path_weight == "length" and cfg.b_radius == 3 and cfg.method == "a+b"


def test_euclidean_start_uses_coordinates_and_objective_uses_routed_length(reference_networks):
    rec = reference_networks[5]
    g = graph_from_record(rec)
    res = optimise_network(g, rec["sink"])
    assert res.initial_tree_weight == "euclidean"
    assert res.summary()["initial_tree_weight"] == "euclidean"
    assert edge_set(res.initial_tree.edges) == edge_set(initial_spanning_tree(g).edges)
    # the objective is evaluated on routed length, whatever the start
    assert network_cost(res.final_tree, rec["sink"]) == pytest.approx(res.final_cost, rel=1e-12)
    # node coordinates alone suffice when the edge attribute is absent
    h = g.copy()
    for _, _, d in h.edges(data=True):
        d.pop("euclidean")
    r2 = optimise_network(h, rec["sink"])
    assert r2.initial_tree_weight == "euclidean"
    assert r2.final_cost == pytest.approx(res.final_cost, rel=1e-12)


def test_euclidean_start_without_coordinates_falls_back_with_warning(reference_networks):
    rec = reference_networks[5]
    g = nx.Graph()
    for n, d in graph_from_record(rec).nodes(data=True):
        g.add_node(n, supply=d["supply"])
    for u, v, d in graph_from_record(rec).edges(data=True):
        g.add_edge(u, v, length=d["length"])
    with pytest.warns(UserWarning, match="using routed length"):
        res = optimise_network(g, rec["sink"])
    assert res.initial_tree_weight == "length"
    ref = optimise_network(g, rec["sink"], config=OptimisationConfig(initial_tree="length"))
    assert res.final_cost == ref.final_cost
    with pytest.warns(UserWarning):
        t = initial_spanning_tree(g)
    assert edge_set(t.edges) == edge_set(ref.initial_tree.edges)


@pytest.mark.parametrize("bad", [None, float("nan"), "n/a"])
def test_euclidean_start_with_invalid_coordinates_falls_back(reference_networks, bad):
    rec = reference_networks[5]
    g = graph_from_record(rec)
    for d in g.edges.values():
        d.pop("euclidean", None)
    node = next(iter(g.nodes))
    g.nodes[node]["x"] = bad
    with pytest.warns(UserWarning, match="using routed length"):
        res = optimise_network(g, rec["sink"])
    assert res.initial_tree_weight == "length"
    assert math.isfinite(res.final_cost)


def test_multistart_includes_baseline_and_is_reproducible(reference_networks_b):
    rec = reference_networks_b[-1]
    g = graph_from_record(rec)
    a_only = optimise_network(g, rec["sink"], config=OptimisationConfig(method="a"))
    cfg = OptimisationConfig(method="multistart", multistart_starts=8, multistart_seed=3)
    r1 = optimise_network(g, rec["sink"], config=cfg)
    r2 = optimise_network(g, rec["sink"], config=cfg)
    assert r1.starts[0].start == 0 and r1.starts[0].final_cost == a_only.final_cost
    assert r1.final_cost <= min(s.final_cost for s in r1.starts) * (1 + 1e-12)
    assert r1.final_cost <= a_only.final_cost
    assert r1.final_cost == r2.final_cost
    assert edge_set(r1.final_tree.edges) == edge_set(r2.final_tree.edges)
    assert [s.final_cost for s in r1.starts] == [s.final_cost for s in r2.starts]
