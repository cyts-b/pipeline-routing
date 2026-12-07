"""Flow-dependent optimisation of single-sink tree networks.

The search follows Yeates et al. (2024) and its supplementary algorithm description:

* **Initial tree.** Minimum spanning tree of the candidate graph (default weight: routed
  length).
* **Algorithm A** (single-edge exchange). For every candidate edge outside the tree and
  every tree edge on the cycle it closes, evaluate the exchanged tree. Steepest descent
  applies the best improving exchange per pass; passes repeat until no exchange improves.
* **Algorithm B** (path insertion). For each emitter and each target node within a graph
  (hop) radius, insert the shortest candidate-graph path between them into the tree and
  evaluate every spanning tree of the resulting graph (each distinct tree once). The best
  improving tree is applied and Algorithm A is resumed. B runs after A has converged.
* **Multi-start A** (optional). Algorithm A from minimum spanning trees of randomly
  perturbed weights; every result is evaluated with the same unperturbed objective.

Objective: sum of edge costs under a cost model (by default the pipeline construction cost
of :class:`pipeline_routing.cost.CostModel`; any user-defined edge-additive model, see
:class:`pipeline_routing.cost.EdgeCostModel`) with flows computed on the tree rooted at
the sink.

Evaluation is incremental and exact: an exchange only changes flows on the cycle it
closes (A) or on the cyclic part of tree + path (B). Flows on these parts are rebuilt
from directly summed hanging supplies (no subtraction), so branches without supply carry
exactly zero flow. Invalid removal sets in B are rejected by a GF(2) independence test of
their fundamental-cycle incidence vectors before evaluation.

Determinism: nodes are ordered canonically by ``repr``; edges, candidate exchanges and
targets are enumerated in that order and ties are resolved in favour of the first
candidate. Searches limited by evaluations or not limited at all are deterministic for
equal inputs; time-limited searches depend on machine speed.

The search is a heuristic. A converged result is a local optimum with respect to the
configured neighbourhoods, not a proven global optimum.
"""

from __future__ import annotations

import itertools
import math
import time
import warnings
from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np

from .config import OptimisationConfig
from .cost import (
    DEFAULT_COST_MODEL,
    CostModelLike,
    as_cost_model,
    checked_edge_cost,
    edge_attribute_values,
    is_default_model,
    model_to_dict,
)
from .evaluation import LENGTH, NetworkEvaluation, evaluate_network
from .flows import SUPPLY, FlowError, node_supplies

_INF = math.inf


class _Limit(Exception):
    """Internal: a computational budget was exhausted."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason
        self.best: Any = None


class _Budget:
    __slots__ = ("deadline", "max_evals", "evals", "t0")

    def __init__(self, time_limit: float | None, max_evals: int | None):
        self.t0 = time.perf_counter()
        self.deadline = self.t0 + time_limit if time_limit is not None else _INF
        self.max_evals = max_evals if max_evals is not None else _INF
        self.evals = 0

    def tick(self) -> None:
        if self.evals >= self.max_evals:
            raise _Limit("evaluation_limit")
        self.evals += 1
        if (self.evals & 255) == 0 and time.perf_counter() > self.deadline:
            raise _Limit("time_limit")

    def check_time(self) -> None:
        if time.perf_counter() > self.deadline:
            raise _Limit("time_limit")

    def elapsed(self) -> float:
        return time.perf_counter() - self.t0


def _independent(vecs: Iterable[int]) -> bool:
    """True if the bit vectors are linearly independent over GF(2) (Gaussian elimination)."""
    basis: dict[int, int] = {}
    for v in vecs:
        while v:
            h = v.bit_length() - 1
            b = basis.get(h)
            if b is None:
                basis[h] = v
                break
            v ^= b
        else:
            return False
    return True


class _Problem:
    """Candidate graph in canonical integer indexing."""

    def __init__(
        self,
        graph: nx.Graph,
        sink: Hashable,
        cost_model: CostModelLike,
        length: str,
        supply: str,
    ):
        if graph.is_directed() or graph.is_multigraph():
            raise ValueError("the candidate graph must be an undirected simple graph")
        if nx.number_of_selfloops(graph):
            raise ValueError("the candidate graph contains self-loops")
        sup = node_supplies(graph, sink, supply)
        if not nx.is_connected(graph):
            comps = sorted(nx.connected_components(graph), key=len, reverse=True)
            stranded = [n for c in comps if sink not in c for n in c if sup.get(n, 0) > 0]
            raise FlowError(
                f"the candidate graph is disconnected ({len(comps)} components); "
                f"emitters not connected to the sink: {stranded[:10]}"
            )
        self.graph = graph
        self.cost_model = cost_model
        self.length_attr = length
        self.supply_attr = supply
        self.nodes: list[Hashable] = sorted(graph.nodes, key=repr)
        self.index = {n: i for i, n in enumerate(self.nodes)}
        self.n = len(self.nodes)
        self.sink = self.index[sink]
        self.sup = [0.0 if n == sink else sup[n] for n in self.nodes]
        edges = []
        self.length: dict[tuple[int, int], float] = {}
        for u, v, d in graph.edges(data=True):
            i, j = sorted((self.index[u], self.index[v]))
            if length not in d:
                raise ValueError(f"edge {(u, v)!r} has no {length!r} attribute")
            ln = float(d[length])
            if not (math.isfinite(ln) and ln >= 0):
                raise ValueError(f"invalid {length!r} on edge {(u, v)!r}")
            edges.append((i, j))
            self.length[(i, j)] = ln
        edges.sort()
        self.edges = edges
        self.adj: list[list[int]] = [[] for _ in range(self.n)]
        for i, j in edges:
            self.adj[i].append(j)
            self.adj[j].append(i)
        # canonical internal graph for shortest paths and neighbourhoods
        self.G = nx.Graph()
        self.G.add_nodes_from(range(self.n))
        for i, j in edges:
            self.G.add_edge(i, j, length=self.length[(i, j)])
        cm = cost_model
        if is_default_model(cm):
            self._den = math.pi * cm.density * cm.velocity
            self._sec = cm.seconds_per_year
            self._abc = (cm.a, cm.b, cm.c, cm.price_factor)
        else:
            # user-defined model: declared edge attributes, read once per edge
            self._attrs = {}
            for u, v, d in graph.edges(data=True):
                i, j = sorted((self.index[u], self.index[v]))
                self._attrs[(i, j)] = edge_attribute_values(cm, d, (u, v))
            self.cost = self._custom_cost

    # identical arithmetic to CostModel.edge_cost; i, j index the edge (unused here)
    def cost(self, q: float, length_m: float, i: int, j: int) -> float:
        if q == 0.0 or length_m == 0.0:
            return 0.0
        a, b, c, pf = self._abc
        d = math.sqrt(4.0 * (q * 1000.0 / self._sec) / self._den)
        return pf * (a * d * d + b * d + c) * (length_m / 1000.0)

    def _custom_cost(self, q: float, length_m: float, i: int, j: int) -> float:
        if q == 0.0 or length_m == 0.0:
            return 0.0
        e = (i, j) if i < j else (j, i)
        return checked_edge_cost(
            self.cost_model,
            q,
            length_m,
            self._attrs[e],
            (self.nodes[e[0]], self.nodes[e[1]]),
        )

    def edge_weight(self, i: int, j: int, kind: str) -> float:
        u, v = self.nodes[i], self.nodes[j]
        if kind == "unit":
            return 1.0
        if kind == "length":
            return self.length[(min(i, j), max(i, j))]
        d = self.graph.edges[u, v]
        if kind == "euclidean":
            if "euclidean" in d:
                return float(d["euclidean"])
            return _euclidean(self.graph, u, v)
        if kind == "routing_weight":
            if "routing_weight" not in d:
                raise ValueError(
                    "initial_tree='routing_weight' requires a 'routing_weight' edge attribute"
                )
            return float(d["routing_weight"])
        raise ValueError(kind)

    def mst(self, weights: list[float]) -> list[tuple[int, int]]:
        """Kruskal; ties resolved by canonical edge order (stable sort)."""
        order = sorted(range(len(self.edges)), key=lambda k: weights[k])
        parent = list(range(self.n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        out = []
        for k in order:
            i, j = self.edges[k]
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[ri] = rj
                out.append((i, j))
                if len(out) == self.n - 1:
                    break
        return out


def _euclidean(graph: nx.Graph, u: Hashable, v: Hashable) -> float:
    try:
        a, b = graph.nodes[u], graph.nodes[v]
        return math.hypot(float(a["x"]) - float(b["x"]), float(a["y"]) - float(b["y"]))
    except KeyError as ex:
        raise ValueError(
            "Euclidean weights need 'euclidean' edge or 'x'/'y' node attributes"
        ) from ex


def _finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _has_euclidean(graph: nx.Graph) -> bool:
    """True if every edge has a finite Euclidean length (edge attribute or node coordinates)."""
    nodes = graph.nodes
    for u, v, d in graph.edges(data=True):
        if "euclidean" in d:
            if _finite(d["euclidean"]):
                continue
            return False
        if not all(_finite(nodes[n].get(k)) for n in (u, v) for k in ("x", "y")):
            return False
    return True


def resolve_initial_tree_weight(graph: nx.Graph, weight: str) -> str:
    """Initial-tree weight actually used for ``graph``.

    ``"euclidean"`` needs a ``euclidean`` edge attribute or ``x``/``y`` node coordinates on
    every edge. Graphs without this information (for example a hand-made graph with lengths
    only) fall back to ``"length"`` with a :class:`UserWarning`; the weight used is reported
    in :attr:`OptimisationResult.initial_tree_weight`. Other weights are returned unchanged.
    """
    if weight == "euclidean" and not _has_euclidean(graph):
        warnings.warn(
            "initial_tree='euclidean' needs 'euclidean' edge or 'x'/'y' node attributes; "
            "using routed length for the initial tree instead",
            UserWarning,
            stacklevel=3,
        )
        return "length"
    return weight


class _Tree:
    """Spanning tree rooted at the sink with subtree supplies and edge costs."""

    __slots__ = ("P", "parent", "depth", "children", "sub", "lenp", "ec", "cost", "edgeset")

    def __init__(self, P: _Problem, edges: Iterable[tuple[int, int]]):
        self.P = P
        n = P.n
        adj: list[list[int]] = [[] for _ in range(n)]
        es = set()
        for i, j in edges:
            key = (i, j) if i < j else (j, i)
            if key not in P.length:
                raise ValueError("tree edge is not a candidate edge")
            es.add(key)
            adj[i].append(j)
            adj[j].append(i)
        root = P.sink
        parent = [-1] * n
        depth = [0] * n
        seen = [False] * n
        seen[root] = True
        order = [root]
        for x in order:
            for y in adj[x]:
                if not seen[y]:
                    seen[y] = True
                    parent[y] = x
                    depth[y] = depth[x] + 1
                    order.append(y)
        if len(order) != n or len(es) != n - 1:
            raise ValueError("edges do not form a spanning tree")
        children: list[list[int]] = [[] for _ in range(n)]
        for x in order[1:]:
            children[parent[x]].append(x)
        sub = list(P.sup)
        for x in reversed(order[1:]):
            sub[parent[x]] += sub[x]
        lenp = [0.0] * n
        ec = [0.0] * n
        total = 0.0
        for x in order[1:]:
            p = parent[x]
            ln = P.length[(x, p) if x < p else (p, x)]
            lenp[x] = ln
            c = P.cost(sub[x], ln, x, p)
            ec[x] = c
            total += c
        self.parent, self.depth, self.children = parent, depth, children
        self.sub, self.lenp, self.ec, self.cost, self.edgeset = sub, lenp, ec, total, es

    def has(self, i: int, j: int) -> bool:
        return ((i, j) if i < j else (j, i)) in self.edgeset

    def edges(self) -> list[tuple[int, int]]:
        return sorted(self.edgeset)

    def paths(self, u: int, v: int) -> tuple[list[int], list[int]]:
        """Child nodes of the tree edges on the paths u -> lca and v -> lca."""
        parent, depth = self.parent, self.depth
        pu: list[int] = []
        pv: list[int] = []
        while depth[u] > depth[v]:
            pu.append(u)
            u = parent[u]
        while depth[v] > depth[u]:
            pv.append(v)
            v = parent[v]
        while u != v:
            pu.append(u)
            u = parent[u]
            pv.append(v)
            v = parent[v]
        return pu, pv

    def hanging(self, x: int, excluded: set[int] | int | None) -> float:
        """Supply of x plus subtree supplies of its children not in ``excluded`` (direct sum)."""
        s = self.P.sup[x]
        sub = self.sub
        if excluded is None:
            for c in self.children[x]:
                s += sub[c]
        elif isinstance(excluded, int):
            for c in self.children[x]:
                if c != excluded:
                    s += sub[c]
        else:
            for c in self.children[x]:
                if c not in excluded:
                    s += sub[c]
        return s


@dataclass
class _Move:
    kind: str
    removed: tuple[int, ...]  # child nodes of removed tree edges
    added: tuple[tuple[int, int], ...]
    delta: float


class _Search:
    def __init__(self, P: _Problem, cfg: OptimisationConfig):
        self.P = P
        self.cfg = cfg
        self.paths: dict[int, dict[int, list[int]]] = {}
        self.targets: dict[int, list[int]] = {}
        self.b_enumerated = 0
        self.b_skipped_trees = 0
        self.truncated_paths = 0
        self.pass_truncated = 0

    # ------------------------------------------------------------------ Algorithm A
    def a_pass(self, T: _Tree, budget: _Budget) -> _Move | None:
        P, cfg = self.P, self.cfg
        cost = P.cost
        best_d = -cfg.relative_tolerance * abs(T.cost)
        best: _Move | None = None
        first = cfg.strategy == "first"
        ec, lenp, parent = T.ec, T.lenp, T.parent
        try:
            for u, v in P.edges:
                if (u, v) in T.edgeset:
                    continue
                pu, pv = T.paths(u, v)
                a = len(pu)
                R = pu[::-1] + pv  # ring nodes, from the lca along u's branch, then v's branch
                m = len(R)
                # hanging supplies, ring children excluded, summed directly
                h = [0.0] * m
                for k in range(m):
                    x = R[k]
                    if k < a:
                        rc = R[k + 1] if k + 1 < a else None
                    else:
                        rc = R[k - 1] if k > a else None
                    h[k] = T.hanging(x, rc)
                # ring edge k (0..m): child node / length
                L = [0.0] * (m + 1)
                Ei = [u] * (m + 1)  # end nodes of ring edge k (for edge attributes)
                Ej = [v] * (m + 1)
                child = [-1] * (m + 1)
                old = 0.0
                for k in range(m + 1):
                    if k < a:
                        x = R[k]
                    elif k > a:
                        x = R[k - 1]
                    else:
                        continue
                    child[k] = x
                    Ei[k] = x
                    Ej[k] = parent[x]
                    L[k] = lenp[x]
                    old += ec[x]
                L[a] = P.length[(u, v)]
                # removal candidates in canonical tree-edge order
                rpos = [k for k in range(m + 1) if k != a]
                rpos.sort(key=lambda k: _ckey(child[k], parent[child[k]]))
                for r in rpos:
                    budget.tick()
                    new = 0.0
                    s = 0.0
                    for k in range(r - 1, -1, -1):
                        s += h[k]
                        new += cost(s, L[k], Ei[k], Ej[k])
                    s = 0.0
                    for k in range(r + 1, m + 1):
                        s += h[k - 1]
                        new += cost(s, L[k], Ei[k], Ej[k])
                    d = new - old
                    if d < best_d:
                        best_d = d
                        best = _Move("A", (child[r],), ((u, v),), d)
                        if first:
                            return best
        except _Limit as ex:
            ex.best = best
            raise
        return best

    # ------------------------------------------------------------------ Algorithm B
    def _targets(self, node: int) -> list[int]:
        if node in self.targets:
            return self.targets[node]
        cfg, P = self.cfg, self.P
        if cfg.b_neighbourhood == "fixed":
            dist = nx.single_source_shortest_path_length(P.G, node, cutoff=cfg.b_radius)
        else:
            r = 1
            while True:
                dist = nx.single_source_shortest_path_length(P.G, node, cutoff=r)
                nsup = sum(1 for x in dist if x != node and P.sup[x] > 0)
                if nsup >= cfg.b_min_targets or r >= cfg.b_max_radius or len(dist) == P.n:
                    break
                r += 1
        tg = sorted(
            x for x, dd in dist.items() if dd >= 1 and (cfg.b_targets == "all" or P.sup[x] > 0)
        )
        self.targets[node] = tg
        return tg

    def _path(self, node: int, t: int) -> list[int]:
        if node not in self.paths:
            w = self.cfg.b_path_weight
            G = self.P.G
            if w == "hop":
                self.paths[node] = nx.single_source_shortest_path(G, node)
            else:
                if (
                    w == "euclidean"
                    and "euclidean" not in next(iter(G.edges(data=True)), (0, 0, {}))[2]
                ):
                    for i, j in self.P.edges:
                        G.edges[i, j]["euclidean"] = self.P.edge_weight(i, j, "euclidean")
                self.paths[node] = nx.single_source_dijkstra_path(G, node, weight=w)
        return self.paths[node][t]

    def b_pass(self, T: _Tree, budget: _Budget, skip_redundant: bool) -> _Move | None:
        P, cfg = self.P, self.cfg
        best_d = -cfg.relative_tolerance * abs(T.cost)
        best: _Move | None = None
        first = cfg.strategy == "first"
        cap = cfg.b_max_trees_per_path if cfg.b_max_trees_per_path is not None else _INF
        kmin = 2 if skip_redundant else 0
        self.pass_truncated = 0
        enum_tick = 0
        try:
            for node in range(P.n):
                if node == P.sink or P.sup[node] <= 0:
                    continue
                for t in self._targets(node):
                    path = self._path(node, t)
                    new_edges = [
                        (a, b, P.length[(a, b) if a < b else (b, a)])
                        for a, b in zip(path[:-1], path[1:], strict=True)
                        if not T.has(a, b)
                    ]
                    m = len(new_edges)
                    if m == 0 or m < kmin:
                        continue
                    region = self._region(T, path)
                    cyc = []
                    for a, b, _ in new_edges:
                        pa, pb = T.paths(a, b)
                        cyc.append(pa + pb)
                    cyc_sets = [set(c) for c in cyc]
                    count = 0
                    if skip_redundant:
                        self.b_skipped_trees += 1 + sum(len(c) for c in cyc)
                    try:
                        for k in range(kmin, m + 1):
                            for S in itertools.combinations(range(m), k):
                                cand = sorted(set().union(*[cyc[i] for i in S])) if k else []
                                added = [new_edges[i] for i in S]
                                mask = {
                                    y: sum(1 << jj for jj, i in enumerate(S) if y in cyc_sets[i])
                                    for y in cand
                                }
                                for R in itertools.combinations(cand, k):
                                    self.b_enumerated += 1
                                    enum_tick += 1
                                    if (enum_tick & 4095) == 0:
                                        budget.check_time()
                                    if not _independent(mask[y] for y in R):
                                        continue
                                    d = self._multi_delta(T, region, R, added)
                                    if d is None:  # pragma: no cover - excluded by GF(2) test
                                        continue
                                    count += 1
                                    if count > cap:
                                        raise _Limit("trees_per_path")
                                    budget.tick()
                                    if d < best_d:
                                        best_d = d
                                        best = _Move(
                                            "B", tuple(R), tuple((a, b) for a, b, _ in added), d
                                        )
                                        if first:
                                            return best
                    except _Limit as ex:
                        if ex.reason != "trees_per_path":
                            raise
                        self.truncated_paths += 1
                        self.pass_truncated += 1
        except _Limit as ex:
            ex.best = best
            raise
        return best

    @staticmethod
    def _region(T: _Tree, path: list[int]):
        """Nodes of the cyclic part of T + path, their hanging supplies and old cost."""
        K: set[int] = set()
        parent, depth = T.parent, T.depth
        for a, b in zip(path[:-1], path[1:], strict=True):
            pu, pv = T.paths(a, b)
            K.update(pu)
            K.update(pv)
            K.add(a)
            K.add(b)
            if pu:
                K.add(parent[pu[-1]])
            elif pv:
                K.add(parent[pv[-1]])
        top = min(K, key=lambda y: (depth[y], y))
        h = {}
        old = 0.0
        for y in K:
            if y != top:
                h[y] = T.hanging(y, K)
                old += T.ec[y]
        return K, h, old, top

    def _multi_delta(self, T: _Tree, region, removed, added) -> float | None:
        K, h, old, top = region
        rem = set(removed)
        parent, lenp = T.parent, T.lenp
        adj: dict[int, list[tuple[int, float]]] = {y: [] for y in K}
        for y in K:
            if y != top and y not in rem:
                p = parent[y]
                ln = lenp[y]
                adj[y].append((p, ln))
                adj[p].append((y, ln))
        for a, b, ln in added:
            adj[a].append((b, ln))
            adj[b].append((a, ln))
        par: dict[int, tuple[int, float]] = {top: (-1, 0.0)}
        order = [top]
        for x in order:
            for y, ln in adj[x]:
                if y not in par:
                    par[y] = (x, ln)
                    order.append(y)
        if len(order) != len(K):
            return None
        s = dict(h)
        s[top] = 0.0
        new = 0.0
        cost = self.P.cost
        for x in reversed(order[1:]):
            p, ln = par[x]
            new += cost(s[x], ln, x, p)
            s[p] += s[x]
        return new - old


def _ckey(x: int, p: int) -> tuple[int, int]:
    return (x, p) if x < p else (p, x)


def _apply(P: _Problem, T: _Tree, mv: _Move) -> _Tree:
    rem = set(mv.removed)
    es = [(x, T.parent[x]) for x in range(P.n) if T.parent[x] >= 0 and x not in rem]
    es += list(mv.added)
    return _Tree(P, es)


# ---------------------------------------------------------------------- results
@dataclass
class StartRecord:
    """One start of a multi-start search."""

    start: int
    initial_cost: float
    final_cost: float
    evaluations: int
    a_moves: int
    stop_reason: str


@dataclass
class OptimisationResult:
    """Result of :func:`optimise_network`.

    Costs are in the cost model currency. ``a_gain`` is the reduction achieved by the
    initial Algorithm A stage; ``b_gain`` the further reduction of the Algorithm B stage
    (including Algorithm A moves resumed after B moves); ``multistart_gain`` the further
    reduction from additional starts.
    """

    sink: Hashable
    initial_tree: nx.Graph
    final_tree: nx.Graph
    initial_cost: float
    cost_after_a: float
    final_cost: float
    evaluation: NetworkEvaluation
    a_moves: int
    b_moves: int
    a_moves_in_b: int
    evaluations_a: int
    evaluations_b: int
    evaluations_multistart: int
    runtime_a: float
    runtime_b: float
    runtime_multistart: float
    runtime_total: float
    stop_reason_a: str
    stop_reason_b: str
    stop_reason_multistart: str
    a_converged: bool
    search_converged: bool
    enumeration_truncated: bool
    truncated_paths: int
    b_trees_enumerated: int
    history: list[dict[str, Any]] = field(default_factory=list)
    starts: list[StartRecord] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=dict)
    cost_model: dict[str, Any] = field(default_factory=dict)
    initial_tree_weight: str = ""

    @property
    def a_gain(self) -> float:
        return self.initial_cost - self.cost_after_a

    @property
    def b_gain(self) -> float:
        return self.cost_after_a - self.final_cost if self.config.get("method") == "a+b" else 0.0

    @property
    def multistart_gain(self) -> float:
        return (
            self.cost_after_a - self.final_cost
            if self.config.get("method") == "multistart"
            else 0.0
        )

    @property
    def evaluations(self) -> int:
        return self.evaluations_a + self.evaluations_b + self.evaluations_multistart

    def summary(self) -> dict[str, Any]:
        """JSON-serialisable summary (without trees)."""
        return {
            "initial_cost": self.initial_cost,
            "cost_after_a": self.cost_after_a,
            "final_cost": self.final_cost,
            "a_gain": self.a_gain,
            "b_gain": self.b_gain,
            "multistart_gain": self.multistart_gain,
            "a_gain_relative": self.a_gain / self.initial_cost if self.initial_cost else 0.0,
            "b_gain_relative": self.b_gain / self.cost_after_a if self.cost_after_a else 0.0,
            "a_moves": self.a_moves,
            "b_moves": self.b_moves,
            "a_moves_in_b": self.a_moves_in_b,
            "evaluations_a": self.evaluations_a,
            "evaluations_b": self.evaluations_b,
            "evaluations_multistart": self.evaluations_multistart,
            "runtime_a_s": self.runtime_a,
            "runtime_b_s": self.runtime_b,
            "runtime_multistart_s": self.runtime_multistart,
            "runtime_total_s": self.runtime_total,
            "stop_reason_a": self.stop_reason_a,
            "stop_reason_b": self.stop_reason_b,
            "stop_reason_multistart": self.stop_reason_multistart,
            "a_converged": self.a_converged,
            "search_converged": self.search_converged,
            "enumeration_truncated": self.enumeration_truncated,
            "truncated_paths": self.truncated_paths,
            "b_trees_enumerated": self.b_trees_enumerated,
            "initial_tree_weight": self.initial_tree_weight,
            "built_length_m": self.evaluation.built_length,
            "total_supply_t_per_year": self.evaluation.total_supply,
            "starts": [vars(s) for s in self.starts],
            "history": self.history,
            "config": self.config,
            "cost_model": self.cost_model,
        }


def _to_graph(P: _Problem, T: _Tree) -> nx.Graph:
    g = P.graph
    out = nx.Graph()
    out.graph.update(g.graph)
    for i in range(P.n):
        n = P.nodes[i]
        out.add_node(n, **g.nodes[n])
    for i, j in T.edges():
        u, v = P.nodes[i], P.nodes[j]
        out.add_edge(u, v, **g.edges[u, v])
    return out


def _run_a(
    S: _Search, T: _Tree, budget: _Budget, hist: list, stage: str, t_ref: float
) -> tuple[_Tree, int, str]:
    """Algorithm A to convergence within the budget. Returns (tree, moves, stop reason)."""
    moves = 0
    while True:
        try:
            mv = S.a_pass(T, budget)
        except _Limit as ex:
            if ex.best is not None:
                T = _apply(S.P, T, ex.best)
                moves += 1
                hist.append(_hrec(stage, "A", T.cost, budget, t_ref))
            return T, moves, ex.reason
        if mv is None:
            return T, moves, "converged"
        T = _apply(S.P, T, mv)
        moves += 1
        hist.append(_hrec(stage, "A", T.cost, budget, t_ref))


def _hrec(stage: str, kind: str, cost: float, budget: _Budget, t_ref: float) -> dict[str, Any]:
    return {
        "stage": stage,
        "move": kind,
        "cost": cost,
        "evaluations_in_stage": budget.evals,
        "time_s": time.perf_counter() - t_ref,
    }


def optimise_network(
    graph: nx.Graph,
    sink: Hashable,
    cost_model: CostModelLike = DEFAULT_COST_MODEL,
    config: OptimisationConfig | None = None,
    initial_tree: nx.Graph | Iterable[tuple[Hashable, Hashable]] | None = None,
    length: str = LENGTH,
    supply: str = SUPPLY,
) -> OptimisationResult:
    """Optimise a single-sink tree network on a candidate graph.

    Args:
        graph: Connected undirected candidate graph. Nodes carry ``supply`` (t/yr; emitters
            positive, junctions zero); edges carry ``length`` (m) and optionally
            ``euclidean`` (m) and ``routing_weight``.
        sink: The sink node.
        cost_model: Edge cost model: the default pipeline :class:`CostModel`, an
            :class:`~pipeline_routing.cost.EdgeCostModel` or a function
            ``f(flow, length, **attributes)`` (see :func:`~pipeline_routing.cost.as_cost_model`).
        config: Optimisation settings (default :class:`OptimisationConfig`).
        initial_tree: Optional initial spanning tree (graph or edge list). By default
            the minimum spanning tree for ``config.initial_tree`` weights.
        length: Edge attribute used as pipeline length by the cost model.
        supply: Node supply attribute.

    Returns:
        :class:`OptimisationResult`. The final tree is the best valid tree found. If a
        budget stops the search, the result reports it and does not claim convergence.
    """
    cfg = config or OptimisationConfig()
    cfg.validate()
    t_start = time.perf_counter()
    cost_model = as_cost_model(cost_model)
    P = _Problem(graph, sink, cost_model, length, supply)
    S = _Search(P, cfg)
    init_weight = resolve_initial_tree_weight(graph, cfg.initial_tree)
    if initial_tree is None:
        w = [P.edge_weight(i, j, init_weight) for i, j in P.edges]
        T = _Tree(P, P.mst(w))
    else:
        es = initial_tree.edges() if isinstance(initial_tree, nx.Graph) else initial_tree
        T = _Tree(P, [(P.index[u], P.index[v]) for u, v in es])
    T_init = T
    hist: list[dict[str, Any]] = [
        {"stage": "initial", "move": "", "cost": T.cost, "evaluations_in_stage": 0, "time_s": 0.0}
    ]

    budget_a = _Budget(cfg.a_time_limit, cfg.a_max_evaluations)
    T, a_moves, stop_a = _run_a(S, T, budget_a, hist, "A", t_start)
    runtime_a = budget_a.elapsed()
    cost_after_a = T.cost
    a_converged = stop_a == "converged"

    b_moves = a_in_b = evals_b = evals_ms = 0
    runtime_b = runtime_ms = 0.0
    stop_b = stop_ms = "not_run"
    search_converged = a_converged
    starts: list[StartRecord] = []

    if cfg.method == "a+b":
        if not a_converged:
            stop_b = "not_run_a_not_converged"
            search_converged = False
        else:
            budget_b = _Budget(cfg.b_time_limit, cfg.b_max_evaluations)
            while True:
                try:
                    mv = S.b_pass(T, budget_b, cfg.b_skip_redundant)
                except _Limit as ex:
                    if ex.best is not None:
                        T = _apply(P, T, ex.best)
                        b_moves += 1
                        hist.append(_hrec("B", "B", T.cost, budget_b, t_start))
                    stop_b = ex.reason
                    break
                if mv is None:
                    stop_b = (
                        "converged"
                        if S.pass_truncated == 0
                        else "no_improvement_enumeration_truncated"
                    )
                    break
                T = _apply(P, T, mv)
                b_moves += 1
                hist.append(_hrec("B", "B", T.cost, budget_b, t_start))
                T, k, stop = _run_a(S, T, budget_b, hist, "B", t_start)
                a_in_b += k
                if stop != "converged":
                    stop_b = stop
                    break
            evals_b = budget_b.evals
            runtime_b = budget_b.elapsed()
            search_converged = stop_b == "converged"
    elif cfg.method == "multistart":
        budget_ms = _Budget(cfg.multistart_time_limit, cfg.multistart_max_evaluations)
        starts.append(StartRecord(0, T_init.cost, T.cost, budget_a.evals, a_moves, stop_a))
        best = T
        tol = cfg.relative_tolerance
        rng = np.random.default_rng(cfg.multistart_seed)
        base = [P.edge_weight(i, j, init_weight) for i, j in P.edges]
        stop_ms = "completed"
        for s in range(1, cfg.multistart_starts):
            f = rng.uniform(
                1.0 - cfg.multistart_perturbation, 1.0 + cfg.multistart_perturbation, len(base)
            )
            T0 = _Tree(P, P.mst([w * float(x) for w, x in zip(base, f, strict=True)]))
            e0 = budget_ms.evals
            local: list[dict[str, Any]] = []
            Ts, k, stop = _run_a(S, T0, budget_ms, local, f"multistart_{s}", t_start)
            starts.append(StartRecord(s, T0.cost, Ts.cost, budget_ms.evals - e0, k, stop))
            if Ts.cost < best.cost - tol * abs(best.cost):
                best = Ts
                hist.append(_hrec("multistart", f"start_{s}", Ts.cost, budget_ms, t_start))
            if stop != "converged":
                stop_ms = stop
                break
        T = best
        evals_ms = budget_ms.evals
        runtime_ms = budget_ms.elapsed()
        search_converged = a_converged and all(st.stop_reason == "converged" for st in starts)

    final_tree = _to_graph(P, T)
    evaluation = evaluate_network(final_tree, sink, cost_model, length, supply)
    return OptimisationResult(
        sink=sink,
        initial_tree=_to_graph(P, T_init),
        final_tree=final_tree,
        initial_cost=T_init.cost,
        cost_after_a=cost_after_a,
        final_cost=T.cost,
        evaluation=evaluation,
        a_moves=a_moves,
        b_moves=b_moves,
        a_moves_in_b=a_in_b,
        evaluations_a=budget_a.evals,
        evaluations_b=evals_b,
        evaluations_multistart=evals_ms,
        runtime_a=runtime_a,
        runtime_b=runtime_b,
        runtime_multistart=runtime_ms,
        runtime_total=time.perf_counter() - t_start,
        stop_reason_a=stop_a,
        stop_reason_b=stop_b,
        stop_reason_multistart=stop_ms,
        a_converged=a_converged,
        search_converged=search_converged,
        enumeration_truncated=S.truncated_paths > 0,
        truncated_paths=S.truncated_paths,
        b_trees_enumerated=S.b_enumerated,
        history=hist,
        starts=starts,
        config=cfg.to_dict(),
        cost_model=model_to_dict(cost_model),
        initial_tree_weight=init_weight if initial_tree is None else "given",
    )


def initial_spanning_tree(
    graph: nx.Graph, weight: str = "euclidean", length: str = LENGTH
) -> nx.Graph:
    """Minimum spanning tree with canonical tie-breaking.

    ``weight`` is ``"euclidean"`` (default; falls back to ``"length"`` with a warning when
    the graph has no Euclidean information), ``"length"``, ``"unit"`` or
    ``"routing_weight"``.
    """
    weight = resolve_initial_tree_weight(graph, weight)
    sink = next(iter(graph.nodes))
    tmp = graph.copy()
    for n in tmp.nodes:
        tmp.nodes[n]["_s"] = 0.0
    P = _Problem(tmp, sink, DEFAULT_COST_MODEL, length, "_s")
    w = [P.edge_weight(i, j, weight) for i, j in P.edges]
    T = _Tree(P, P.mst(w))
    out = _to_graph(P, T)
    for n in out.nodes:
        out.nodes[n].pop("_s", None)
    return out


def _acyclic(n: int, edges: Iterable[tuple[int, int]]) -> bool:
    """True if the edges contain no cycle (union-find)."""
    parent = list(range(n))
    for i, j in edges:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        while parent[j] != j:
            parent[j] = parent[parent[j]]
            j = parent[j]
        if i == j:
            return False
        parent[i] = j
    return True


def exhaustive_optimum(
    graph: nx.Graph,
    sink: Hashable,
    cost_model: CostModelLike = DEFAULT_COST_MODEL,
    length: str = LENGTH,
    supply: str = SUPPLY,
    max_trees: int = 2_000_000,
) -> tuple[float, nx.Graph, int]:
    """Exact minimum-cost spanning tree by complete enumeration (small graphs only).

    Returns ``(cost, tree, number_of_spanning_trees)``. Ties resolve to the first tree in
    canonical edge-combination order.
    """
    cost_model = as_cost_model(cost_model)
    P = _Problem(graph, sink, cost_model, length, supply)
    best_c, best_T, count = _INF, None, 0
    for comb in itertools.combinations(P.edges, P.n - 1):
        if not _acyclic(P.n, comb):
            continue
        count += 1
        if count > max_trees:
            raise RuntimeError("too many spanning trees for exhaustive enumeration")
        T = _Tree(P, comb)
        if T.cost < best_c:
            best_c, best_T = T.cost, T
    assert best_T is not None
    return best_c, _to_graph(P, best_T), count
