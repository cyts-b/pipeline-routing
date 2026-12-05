"""Straightforward reference implementation of the network search with full recomputation.

Every candidate tree is built as a NetworkX graph and evaluated with
:func:`pipeline_routing.evaluation.network_cost`. Candidate definitions, canonical order and
acceptance rule are those documented in :mod:`pipeline_routing.optimise`; only the cost
evaluation and the enumeration of spanning trees are implemented independently.
"""

from __future__ import annotations

import itertools

import networkx as nx

from pipeline_routing.cost import CostModel
from pipeline_routing.evaluation import network_cost


def _key(e):
    a, b = sorted(e, key=repr)
    return (repr(a), repr(b))


def reference_optimise(
    g,
    sink,
    cm: CostModel,
    *,
    mst="length",
    b_paths="length",
    rule="fixed",
    radius=3,
    min_targets=3,
    max_radius=6,
    targets="all",
    use_b=True,
    strategy="steepest",
    tol=1e-12,
):
    nodes = sorted(g.nodes, key=repr)
    # canonical copy (insertion order defines shortest-path ties)
    c = nx.Graph()
    c.add_nodes_from((n, g.nodes[n]) for n in nodes)
    for e in sorted(g.edges, key=_key):
        c.add_edge(*e, **g.edges[e])
    if mst == "unit":
        w = {e: 1.0 for e in c.edges}
    else:
        w = {e: c.edges[e][mst] for e in c.edges}
    order = sorted(c.edges, key=lambda e: (w[e], _key(e)))
    uf = nx.utils.UnionFind(nodes)
    T = nx.Graph()
    T.add_nodes_from(c.nodes(data=True))
    for u, v in order:
        if uf[u] != uf[v]:
            uf.union(u, v)
            T.add_edge(u, v, **c.edges[u, v])

    def cost(t):
        return network_cost(t, sink, cm)

    best = cost(T)
    init = best
    paths = {}
    stats = {"a": 0, "b": 0}

    def a_pass(T, best):
        cand = None
        for e in sorted(c.edges, key=_key):
            if T.has_edge(*e):
                continue
            cyc = nx.shortest_path(T, e[0], e[1])
            for f in sorted(zip(cyc[:-1], cyc[1:], strict=True), key=_key):
                T2 = T.copy()
                T2.add_edge(*e, **c.edges[e])
                T2.remove_edge(*f)
                v = cost(T2)
                if v < best - tol * abs(best) and (cand is None or v < cand[0]):
                    cand = (v, T2)
                    if strategy == "first":
                        return cand
        return cand

    def tg(node):
        if rule == "fixed":
            d = nx.single_source_shortest_path_length(c, node, cutoff=radius)
        else:
            r = 1
            while True:
                d = nx.single_source_shortest_path_length(c, node, cutoff=r)
                k = sum(1 for x in d if x != node and c.nodes[x]["supply"] > 0)
                if k >= min_targets or r >= max_radius or len(d) == len(c):
                    break
                r += 1
        return sorted(
            (
                x
                for x, dd in d.items()
                if dd >= 1 and (targets == "all" or c.nodes[x]["supply"] > 0)
            ),
            key=repr,
        )

    def path(s, t):
        if s not in paths:
            paths[s] = (
                nx.single_source_shortest_path(c, s)
                if b_paths == "hop"
                else nx.single_source_dijkstra_path(c, s, weight=b_paths)
            )
        return paths[s][t]

    def b_pass(T, best):
        cand = None
        for node in nodes:
            if node == sink or c.nodes[node]["supply"] <= 0:
                continue
            for t in tg(node):
                p = path(node, t)
                U = T.copy()
                for a, b in zip(p[:-1], p[1:], strict=True):
                    U.add_edge(a, b, **c.edges[a, b])
                m = U.number_of_edges() - (U.number_of_nodes() - 1)
                if m == 0:
                    continue
                bridges = {frozenset(e) for e in nx.bridges(U)}
                cyc = sorted((e for e in U.edges if frozenset(e) not in bridges), key=_key)
                for rem in itertools.combinations(cyc, m):
                    V = U.copy()
                    V.remove_edges_from(rem)
                    if not nx.is_connected(V):
                        continue
                    v = cost(V)
                    if v < best - tol * abs(best) and (cand is None or v < cand[0]):
                        cand = (v, V)
                        if strategy == "first":
                            return cand
        return cand

    while True:
        r = a_pass(T, best)
        if r:
            best, T = r
            stats["a"] += 1
            continue
        if not use_b:
            break
        r = b_pass(T, best)
        if r:
            best, T = r
            stats["b"] += 1
            continue
        break
    return T, best, init, stats
