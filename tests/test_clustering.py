"""Regional clustering."""

import json
from pathlib import Path

import pytest

from pipeline_routing.clustering import assign_emitters_to_sinks, euclidean_mst_cost
from pipeline_routing.cost import CostModel

DATA = Path(__file__).parent / "data"


def test_reference_three_sink_assignment():
    ref = json.loads((DATA / "reference_clustering.json").read_text())
    emitters = [tuple(e) for e in ref["emitters"]]
    sinks = [(k, *v) for k, v in ref["sinks"].items()]
    r = assign_emitters_to_sinks(emitters, sinks, CostModel(b=44_192.0))
    assert r.objective == pytest.approx(ref["final_cost"], rel=1e-9)
    groups = [sorted(g) for g in ref["final_groups"]]
    assert sorted(sorted(g) for g in r.groups.values()) == sorted(groups)
    assert r.converged and r.objective <= r.initial_objective
    assert all(b < a for a, b in zip(r.history, r.history[1:], strict=False))


def test_empty_cluster_and_coincident_points():
    emitters = [("a", 0.0, 0.0, 1e6), ("b", 0.0, 0.0, 2e6), ("c", 1000.0, 0.0, 1e5)]
    sinks = [("s1", 0.0, 10.0), ("far", 1e7, 1e7)]
    r = assign_emitters_to_sinks(emitters, sinks)
    assert r.groups["far"] == [] and sorted(r.groups["s1"]) == ["a", "b", "c"]
    assert euclidean_mst_cost([], ("s", 0, 0)) == 0.0
    # coincident emitters: one zero-length edge, no cost for it
    c = euclidean_mst_cost([("a", 0, 0, 1e6), ("b", 0, 0, 1e6)], ("s", 1000, 0))
    assert c == pytest.approx(CostModel().edge_cost(2e6, 1000.0))


def test_capacity_dependent_move():
    # an emitter between two sinks joins the cluster where pipeline sharing is cheaper
    emitters = [("big", 0.0, 0.0, 5e6), ("mid", 50_000.0, 0.0, 2e6)]
    sinks = [("west", -10_000.0, 0.0), ("east", 112_000.0, 0.0)]
    r = assign_emitters_to_sinks(emitters, sinks)
    assert r.assignment["big"] == "west"
    assert r.objective <= r.initial_objective


def test_validation():
    with pytest.raises(ValueError):
        assign_emitters_to_sinks([("a", 0, 0, 1)], [])
    with pytest.raises(ValueError):
        assign_emitters_to_sinks([("a", 0, 0, 1), ("a", 1, 1, 1)], [("s", 0, 0)])
