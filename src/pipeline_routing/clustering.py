"""Regional pre-assignment of emitters to several candidate sinks.

The procedure of Yeates et al. (2024) assigns each emitter to one sink before routed
networks are designed per region:

1. Assign every emitter to its nearest sink (Euclidean).
2. For every pair of clusters, take the ``candidate_pairs`` closest emitter pairs across
   the two clusters and evaluate moving either emitter to the other cluster.
3. Apply the move with the lowest total objective if it improves the objective; repeat
   until no move improves (or ``max_iterations``).

Objective: sum over clusters of the construction cost of the Euclidean minimum spanning
tree of the cluster's emitters and its sink, with capacity-dependent pipeline sizing
(:class:`pipeline_routing.cost.CostModel` or a user-defined edge cost model, lengths =
Euclidean distances). User-defined models that need further edge attributes cannot be
used here, because the Euclidean trees have no such attributes.

This is an approximate pre-assignment. It neither routes on the cost raster nor optimises
the tree topology, so it is not a global multi-sink network optimisation. After the
assignment, each region can be routed and optimised independently as a single-sink
problem.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field

import networkx as nx

from .cost import (
    DEFAULT_COST_MODEL,
    CostModelError,
    CostModelLike,
    as_cost_model,
    model_attributes,
)
from .evaluation import network_cost


@dataclass
class ClusteringResult:
    """Emitter-to-sink assignment."""

    assignment: dict[Hashable, Hashable]
    """Emitter id -> sink id."""
    groups: dict[Hashable, list[Hashable]]
    """Sink id -> emitter ids (possibly empty)."""
    objective: float
    initial_objective: float
    iterations: int
    converged: bool
    history: list[float] = field(default_factory=list)


def euclidean_mst_cost(
    emitters: Sequence[tuple[Hashable, float, float, float]],
    sink: tuple[Hashable, float, float],
    cost_model: CostModelLike = DEFAULT_COST_MODEL,
) -> float:
    """Construction cost of the Euclidean MST of emitters ``(id, x, y, supply)`` and a sink
    ``(id, x, y)``; coordinates in metres. Coincident points are joined at zero length."""
    if not emitters:
        return 0.0
    g = nx.Graph()
    g.add_node(("sink", sink[0]), x=sink[1], y=sink[2], supply=0.0)
    for e in emitters:
        g.add_node(("emitter", e[0]), x=e[1], y=e[2], supply=float(e[3]))
    nodes = list(g.nodes)
    for a, b in itertools.combinations(nodes, 2):
        da, db = g.nodes[a], g.nodes[b]
        g.add_edge(a, b, euclidean=math.hypot(da["x"] - db["x"], da["y"] - db["y"]))
    t = nx.minimum_spanning_tree(g, weight="euclidean")
    return network_cost(t, ("sink", sink[0]), cost_model, length="euclidean")


def assign_emitters_to_sinks(
    emitters: Sequence[tuple[Hashable, float, float, float]],
    sinks: Sequence[tuple[Hashable, float, float]],
    cost_model: CostModelLike = DEFAULT_COST_MODEL,
    candidate_pairs: int = 30,
    max_iterations: int = 1000,
) -> ClusteringResult:
    """Capacity-dependent Euclidean regional clustering.

    Args:
        emitters: ``(id, x, y, supply)`` with supply in t/yr (or the model's flow unit),
            coordinates in metres.
        sinks: ``(id, x, y)``.
        cost_model: Cost model of the objective.
        candidate_pairs: Closest cross-cluster emitter pairs examined per cluster pair.
        max_iterations: Safety cap on applied moves.

    Ties (equal distances or objectives) are resolved by input order.
    """
    cost_model = as_cost_model(cost_model)
    if model_attributes(cost_model):
        raise CostModelError(
            "regional clustering evaluates Euclidean trees without edge attributes; the cost "
            f"model needs attributes {list(model_attributes(cost_model))}"
        )
    if not sinks:
        raise ValueError("at least one sink is required")
    if len({e[0] for e in emitters}) != len(emitters) or len({s[0] for s in sinks}) != len(sinks):
        raise ValueError("emitter and sink ids must be unique")
    k = len(sinks)
    asg = [
        min(range(k), key=lambda j, e=e: (math.hypot(e[1] - sinks[j][1], e[2] - sinks[j][2]), j))
        for e in emitters
    ]

    def cost(a: list[int]) -> float:
        return sum(
            euclidean_mst_cost(
                [e for e, s in zip(emitters, a, strict=True) if s == j], sinks[j], cost_model
            )
            for j in range(k)
        )

    cur = cost(asg)
    init = cur
    hist = [cur]
    it = 0
    converged = False
    while it < max_iterations:
        best = None
        for p, q in itertools.combinations(range(k), 2):
            ip = [i for i, s in enumerate(asg) if s == p]
            iq = [i for i, s in enumerate(asg) if s == q]
            dd = sorted(
                (
                    (
                        math.hypot(
                            emitters[a][1] - emitters[b][1], emitters[a][2] - emitters[b][2]
                        ),
                        a,
                        b,
                    )
                    for a in ip
                    for b in iq
                ),
                key=lambda t: t[0],
            )[:candidate_pairs]
            for _, a, b in dd:
                for i, tgt in ((a, q), (b, p)):
                    trial = list(asg)
                    trial[i] = tgt
                    c = cost(trial)
                    if c < cur and (best is None or c < best[0]):
                        best = (c, trial)
        if best is None:
            converged = True
            break
        cur, asg = best
        hist.append(cur)
        it += 1
    groups = {
        s[0]: [e[0] for e, a in zip(emitters, asg, strict=True) if a == j]
        for j, s in enumerate(sinks)
    }
    return ClusteringResult(
        assignment={e[0]: sinks[a][0] for e, a in zip(emitters, asg, strict=True)},
        groups=groups,
        objective=cur,
        initial_objective=init,
        iterations=it,
        converged=converged,
        history=hist,
    )
