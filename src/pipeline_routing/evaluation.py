"""Evaluation of single-sink tree networks: flows, diameters, costs and marginal costs.

Distance quantities are kept separate throughout the package:

* ``euclidean``      straight-line distance between the edge end nodes (m),
* ``length``         physical length of the routed pipeline geometry (m),
* ``routing_weight`` accumulated raster routing weight (cost multiplier x metres; not money),
* hop count          number of graph edges (no attribute).

The engineering cost uses ``length`` by default.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field

import networkx as nx

from .cost import DEFAULT_COST_MODEL, CostModel
from .flows import SUPPLY, tree_flows

LENGTH = "length"


@dataclass
class EdgeResult:
    """Evaluated tree edge, oriented in flow direction (``u`` -> ``v``)."""

    u: Hashable
    v: Hashable
    flow: float
    """Annual flow in t/yr."""
    diameter: float
    """Inner diameter in m (0 for zero flow)."""
    length: float
    """Length used by the cost model in m."""
    cost: float
    """Construction cost (cost model currency)."""


@dataclass
class NetworkEvaluation:
    """Full evaluation of a tree network under a cost model."""

    sink: Hashable
    edges: list[EdgeResult]
    total_cost: float
    total_supply: float
    built_length: float
    """Total length (m) of edges carrying flow."""
    tree_length: float
    """Total length (m) of all tree edges, including zero-flow junction branches."""
    cost_model: CostModel = field(default_factory=CostModel)
    length_attribute: str = LENGTH

    def flows(self) -> dict[tuple[Hashable, Hashable], float]:
        """Mapping of oriented edges to flows (t/yr)."""
        return {(e.u, e.v): e.flow for e in self.edges}


def evaluate_network(
    tree: nx.Graph,
    sink: Hashable,
    cost_model: CostModel = DEFAULT_COST_MODEL,
    length: str = LENGTH,
    supply: str = SUPPLY,
) -> NetworkEvaluation:
    """Compute flows, diameters and construction costs of a single-sink tree.

    This is a straightforward full recomputation and serves as the independent
    numerical reference for the incremental evaluation used by the optimiser.
    """
    flows = tree_flows(tree, sink, supply)
    edges = []
    total = built = tree_len = 0.0
    for (u, v), q in flows.items():
        ln = float(tree.edges[u, v][length])
        if ln < 0:
            raise ValueError(f"negative {length!r} on edge {(u, v)!r}")
        c = cost_model.edge_cost(q, ln)
        d = cost_model.diameter(q) if q > 0 else 0.0
        edges.append(EdgeResult(u, v, q, d, ln, c))
        total += c
        tree_len += ln
        if q > 0:
            built += ln
    total_supply = sum(float(tree.nodes[n].get(supply, 0.0)) for n in tree.nodes if n != sink)
    return NetworkEvaluation(
        sink=sink,
        edges=edges,
        total_cost=total,
        total_supply=total_supply,
        built_length=built,
        tree_length=tree_len,
        cost_model=cost_model,
        length_attribute=length,
    )


def network_cost(
    tree: nx.Graph,
    sink: Hashable,
    cost_model: CostModel = DEFAULT_COST_MODEL,
    length: str = LENGTH,
    supply: str = SUPPLY,
) -> float:
    """Total construction cost of a single-sink tree (full recomputation)."""
    return evaluate_network(tree, sink, cost_model, length, supply).total_cost


@dataclass
class MarginalCost:
    """Fixed-topology marginal construction cost of one emitter.

    ``cost`` is the reduction of total network construction cost when the emitter's
    supply is removed while the tree topology is kept fixed (pipelines then sized for
    the remaining flows; branches left without flow cost nothing). ``cost_per_capacity``
    divides this by the emitter supply and is an investment cost per unit of annual
    transport capacity (currency per t/yr), not a levelised cost per tonne.
    """

    emitter: Hashable
    node: Hashable
    supply: float
    cost: float
    cost_per_capacity: float


def marginal_emitter_costs(
    tree: nx.Graph,
    sink: Hashable,
    cost_model: CostModel = DEFAULT_COST_MODEL,
    length: str = LENGTH,
    supply: str = SUPPLY,
    emitters: Mapping[Hashable, tuple[Hashable, float]] | None = None,
) -> list[MarginalCost]:
    """Fixed-topology marginal cost of each emitter.

    Args:
        tree: Evaluated tree network.
        sink: Sink node.
        cost_model: Cost model.
        length: Edge length attribute.
        supply: Node supply attribute.
        emitters: Optional mapping ``emitter id -> (node, supply)`` for networks in which
            several emitters share a node. By default every non-sink node with positive
            supply is one emitter.

    This is not a re-optimisation: the network without the emitter might be designed
    differently. Complete re-optimisation requires running the optimiser per emitter.
    """
    base = network_cost(tree, sink, cost_model, length, supply)
    if emitters is None:
        emitters = {
            n: (n, float(d.get(supply, 0.0)))
            for n, d in tree.nodes(data=True)
            if n != sink and float(d.get(supply, 0.0)) > 0
        }
    by_node: dict[Hashable, list[tuple[Hashable, float]]] = {}
    for eid, (node, q) in emitters.items():
        if q <= 0:
            raise ValueError(f"emitter {eid!r} must have a positive supply")
        if node not in tree:
            raise ValueError(f"emitter {eid!r} refers to unknown node {node!r}")
        by_node.setdefault(node, []).append((eid, float(q)))
    for node, items in by_node.items():
        if node == sink:
            continue
        node_q = float(tree.nodes[node].get(supply, 0.0))
        if abs(sum(q for _, q in items) - node_q) > 1e-9 * max(node_q, 1.0):
            raise ValueError(f"emitter supplies at node {node!r} do not add up to its supply")
    out = []
    work = tree.copy()
    for eid, (node, q) in emitters.items():
        if node == sink:
            out.append(MarginalCost(eid, node, q, 0.0, 0.0))
            continue
        old = float(work.nodes[node].get(supply, 0.0))
        # remaining supply of the other emitters at the node, summed directly
        remaining = sum(qq for ee, qq in by_node[node] if ee != eid)
        work.nodes[node][supply] = remaining
        try:
            c = network_cost(work, sink, cost_model, length, supply)
        finally:
            work.nodes[node][supply] = old
        out.append(MarginalCost(eid, node, q, base - c, (base - c) / q))
    return out
