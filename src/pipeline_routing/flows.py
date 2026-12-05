"""Flow assignment on single-sink tree networks.

Supplies are annual CO2 quantities in tonnes per year (t/yr). Every non-sink node
carries a non-negative ``supply`` (emitters > 0, junctions 0). The sink receives the
total supply. A negative ``supply`` is only accepted at the sink, where it is
interpreted as an explicit demand that must balance the other supplies. A positive
supply at the sink is an emitter located at the sink (it needs no pipeline).

Flows are computed by rooting the tree at the sink and summing the supplies of each
subtree using additions of non-negative numbers only. Consequently

* a subtree without positive supply has a flow of exactly ``0.0``, and
* a subtree with any positive supply has a strictly positive flow, however small it is
  relative to the total supply.

No relative rounding threshold is applied.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping

import networkx as nx

SUPPLY = "supply"
"""Default node attribute holding supplies in t/yr."""

BALANCE_RTOL = 1e-9
"""Relative tolerance for supply/demand balance checks.

Summing up to ~10**6 double-precision terms gives a relative rounding error well below
1e-10, so 1e-9 accepts every correctly balanced input while still detecting any
physically meaningful imbalance.
"""


class FlowError(ValueError):
    """Raised for invalid or unsupported flow configurations."""


def node_supplies(graph: nx.Graph, sink: Hashable, supply: str = SUPPLY) -> dict[Hashable, float]:
    """Return validated non-sink supplies (t/yr) and check the sink demand.

    Raises:
        FlowError: for missing sink, non-finite or negative non-sink supplies, or an
            explicit sink demand that does not balance the other supplies.
    """
    if sink not in graph:
        raise FlowError(f"sink {sink!r} is not a node of the network")
    out: dict[Hashable, float] = {}
    total = 0.0
    for n, data in graph.nodes(data=True):
        q = float(data.get(supply, 0.0))
        if not math.isfinite(q):
            raise FlowError(f"supply of node {n!r} is not finite")
        if n == sink:
            continue
        if q < 0:
            raise FlowError(
                f"node {n!r} has a negative supply ({q}); only the single sink may carry demand"
            )
        out[n] = q
        total += q
    q_sink = float(graph.nodes[sink].get(supply, 0.0))
    if q_sink < 0 and abs(q_sink + total) > BALANCE_RTOL * max(total, abs(q_sink)):
        raise FlowError(
            f"unbalanced network: total supply {total} t/yr but sink demand {-q_sink} t/yr"
        )
    return out


def check_tree(tree: nx.Graph) -> None:
    """Raise :class:`FlowError` unless ``tree`` is a connected, acyclic simple graph."""
    if tree.is_directed() or tree.is_multigraph():
        raise FlowError("an undirected simple graph is required")
    n = tree.number_of_nodes()
    if n == 0:
        raise FlowError("the network is empty")
    if nx.number_of_selfloops(tree):
        raise FlowError("the network contains self-loops")
    if not nx.is_connected(tree):
        comps = nx.number_connected_components(tree)
        raise FlowError(f"the network is disconnected ({comps} components); a tree is required")
    if tree.number_of_edges() != n - 1:
        raise FlowError(
            f"the network contains cycles ({tree.number_of_edges()} edges for {n} nodes); "
            "a tree is required"
        )


def tree_flows(
    tree: nx.Graph, sink: Hashable, supply: str = SUPPLY
) -> dict[tuple[Hashable, Hashable], float]:
    """Flows (t/yr) on every edge of a single-sink tree.

    Args:
        tree: Spanning tree of the network nodes.
        sink: The sink node.
        supply: Node attribute with supplies in t/yr.

    Returns:
        Mapping ``(u, v) -> q`` for every tree edge, oriented in flow direction
        (``v`` is the neighbour of ``u`` closer to the sink). ``q >= 0``; ``q == 0.0``
        exactly for subtrees without supply.
    """
    check_tree(tree)
    sup = node_supplies(tree, sink, supply)
    parent: dict[Hashable, Hashable] = {}
    order = [sink]
    seen = {sink}
    for x in order:
        for y in tree.neighbors(x):
            if y not in seen:
                seen.add(y)
                parent[y] = x
                order.append(y)
    sub = {n: sup[n] for n in order[1:]}
    for x in reversed(order[1:]):
        p = parent[x]
        if p != sink:
            sub[p] += sub[x]
    return {(x, parent[x]): sub[x] for x in order[1:]}


def check_flow_conservation(
    tree: nx.Graph,
    flows: Mapping[tuple[Hashable, Hashable], float],
    sink: Hashable,
    supply: str = SUPPLY,
    rtol: float = BALANCE_RTOL,
) -> None:
    """Verify node balances of a flow assignment; raise :class:`FlowError` on violation.

    At every non-sink node, outflow - inflow must equal the node supply; the sink must
    receive the total supply. Flows must be non-negative and cover every tree edge.
    """
    sup = node_supplies(tree, sink, supply)
    total = sum(sup.values())
    scale = max(total, 1.0)
    net = dict.fromkeys(tree.nodes, 0.0)
    covered = set()
    for (u, v), q in flows.items():
        if q < 0 or not math.isfinite(q):
            raise FlowError(f"invalid flow {q} on edge {(u, v)!r}")
        if not tree.has_edge(u, v):
            raise FlowError(f"flow on {(u, v)!r}, which is not a tree edge")
        net[u] += q
        net[v] -= q
        covered.add(frozenset((u, v)))
    if len(covered) != tree.number_of_edges():
        raise FlowError("flows do not cover every tree edge")
    for n in tree.nodes:
        expected = -total if n == sink else sup[n]
        if abs(net[n] - expected) > rtol * scale:
            raise FlowError(f"flow conservation violated at node {n!r}")
