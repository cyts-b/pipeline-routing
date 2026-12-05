"""Candidate network construction from least-cost raster paths.

Workflow (Yeates et al. 2024, Section 2):

1. Snap terminals (emitters and the sink) to passable raster cells. A terminal inside a
   passable cell is assigned to that cell's centre (ordinary snapping, at most half a cell
   diagonal). A terminal outside the passable coverage (NoData, outside the grid) is
   relocated to the nearest passable cell; the relocation distance is reported as omitted
   connection length, because the network cost does not include it. Terminals in the same
   cell share one node; their identities and supplies are kept individually.
2. Propose paths from each terminal to its ``k`` nearest other terminals (Euclidean);
   unordered pairs are routed once.
3. Merge overlapping routes cell by cell. Nodes of the candidate graph are terminal cells
   and cells where routes meet or branch (degree other than 2); edges are the routed cell
   chains between them.
4. Prune small cycles (3-6 nodes, enclosed node-polygon area below a limit) by removing
   their longest edge, remove dangling non-terminal branches and contract degree-2
   junctions; repeat until nothing changes (or a safety cap).

Node identifiers are flat raster cell indices (``row * width + col``). Edge attributes:

* ``length``          physical routed length (m) through the cell centres,
* ``routing_weight``  accumulated raster routing weight,
* ``euclidean``       straight-line distance between the end nodes (m),
* ``cells``           routed cell chain, ordered from the smaller to the larger node id.

Parallel routed alternatives between the same two nodes are kept: every alternative after
the shortest is split at an interior cell, which becomes a junction node, so the graph
stays simple without discarding a route. Contraction never creates parallel edges.

Contraction changes hop distances and therefore the Algorithm B neighbourhood, which is
defined in hops; the optimiser is intended to run on the contracted graph.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np

from .config import RoutingConfig
from .raster import CostRaster, RasterGraph, build_raster_graph, path_length, snap_points
from .routing import RoutedPath, least_cost_paths, nearest_pairs


class CandidateNetworkError(ValueError):
    """Raised when a valid candidate network cannot be constructed."""


@dataclass
class Terminals:
    """Emitters and one sink.

    Attributes:
        ids: Terminal identifiers (unique).
        x, y: Coordinates in the raster CRS.
        supply: Annual supply in t/yr (emitters > 0; the sink's value is ignored).
        sink: Identifier of the sink.
    """

    ids: Sequence[Hashable]
    x: Sequence[float]
    y: Sequence[float]
    supply: Sequence[float]
    sink: Hashable

    def __post_init__(self) -> None:
        n = len(self.ids)
        if not (len(self.x) == len(self.y) == len(self.supply) == n):
            raise ValueError("ids, x, y and supply must have equal length")
        if len(set(self.ids)) != n:
            raise ValueError("terminal ids must be unique")
        if self.sink not in set(self.ids):
            raise ValueError(f"sink {self.sink!r} is not among the terminal ids")
        for i, q in zip(self.ids, self.supply, strict=True):
            if i != self.sink and not (np.isfinite(q) and q >= 0):
                raise ValueError(f"terminal {i!r} has an invalid supply {q!r}")


@dataclass
class CandidateNetwork:
    """A candidate graph with terminal mapping and construction diagnostics."""

    graph: nx.Graph
    sink: int
    """Node of the sink."""
    terminal_nodes: dict[Hashable, int]
    """Terminal id -> node."""
    raster: CostRaster
    paths: dict[tuple[int, int], RoutedPath] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def emitters(self) -> dict[Hashable, tuple[int, float]]:
        """Emitter id -> (node, supply), for marginal cost assessment."""
        return {
            t: (n, q)
            for t, (n, q) in self.diagnostics["terminal_supply"].items()
            if t != self.diagnostics["sink_id"] and q > 0
        }


def _xy(raster: CostRaster, cell: int) -> tuple[float, float]:
    w = raster.shape[1]
    x, y = raster.cell_centres(cell // w, cell % w)
    return float(x), float(y)


def _chain_attrs(rgraph: RasterGraph, chain: list[int]) -> tuple[float, float]:
    cells = np.asarray(chain, dtype=np.int64)
    ln = path_length(rgraph.raster, cells)
    wt = float(np.asarray(rgraph.matrix[cells[:-1], cells[1:]]).ravel().sum())
    return ln, wt


def _add_chain(g: nx.Graph, rgraph: RasterGraph, chain: list[int]) -> None:
    a, b = chain[0], chain[-1]
    if a > b:
        chain = chain[::-1]
        a, b = b, a
    ln, wt = _chain_attrs(rgraph, chain)
    g.add_edge(a, b, length=ln, routing_weight=wt, cells=chain)


def merge_paths(
    rgraph: RasterGraph, paths: Sequence[RoutedPath] | Sequence[np.ndarray], keep: set[int]
) -> tuple[nx.Graph, dict[str, int]]:
    """Merge raster paths into a simple graph of key cells and routed chains.

    Returns the graph and statistics (``parallel_alternatives_split``, ``closed_loops_removed``).
    """
    steps = nx.Graph()
    for p in paths:
        cells = p.cells if isinstance(p, RoutedPath) else p
        steps.add_nodes_from(int(c) for c in cells[:1])
        steps.add_edges_from(zip(map(int, cells[:-1]), map(int, cells[1:]), strict=True))
    key = {n for n in steps if steps.degree(n) != 2} | (keep & set(steps))
    chains: dict[tuple[int, int], list[list[int]]] = {}
    seen: set[frozenset] = set()
    loops = 0
    for s in sorted(key):
        for nb in sorted(steps.neighbors(s)):
            if frozenset((s, nb)) in seen:
                continue
            chain = [s, nb]
            while chain[-1] not in key:
                prev = chain[-2]
                chain.append(next(x for x in steps.neighbors(chain[-1]) if x != prev))
            for u, v in zip(chain[:-1], chain[1:], strict=True):
                seen.add(frozenset((u, v)))
            a, b = chain[0], chain[-1]
            if a == b:
                loops += 1
                continue
            if a > b:
                chain = chain[::-1]
            chains.setdefault((min(a, b), max(a, b)), []).append(chain)
    g = nx.Graph()
    g.add_nodes_from(sorted(key))
    split = 0
    for (a, b), alts in sorted(chains.items()):
        alts.sort(key=lambda c: (path_length(rgraph.raster, c), c))
        _add_chain(g, rgraph, alts[0])
        for c in alts[1:]:
            if len(c) < 3:  # pragma: no cover - a direct step is always the shortest chain
                raise AssertionError("parallel alternative without interior cell")
            mid = len(c) // 2
            _add_chain(g, rgraph, c[: mid + 1])
            _add_chain(g, rgraph, c[mid:])
            split += 1
    return g, {"parallel_alternatives_split": split, "closed_loops_removed": loops}


def _polygon_area(pts: list[tuple[float, float]]) -> float:
    s = 0.0
    for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1], strict=True):
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def _ordered_cycle(g: nx.Graph, cyc: list[int]) -> list[int] | None:
    k = len(cyc)
    if all(g.has_edge(cyc[i], cyc[(i + 1) % k]) for i in range(k)):
        return cyc
    sub = g.subgraph(cyc)
    try:
        edges = nx.find_cycle(sub)
    except nx.NetworkXNoCycle:
        return None
    order = [e[0] for e in edges]
    return order if len(order) == k else None


def _canonical(g: nx.Graph) -> nx.Graph:
    h = nx.Graph()
    h.add_nodes_from(sorted(g.nodes(data=True), key=lambda t: t[0]))
    h.add_edges_from(
        sorted(
            ((min(u, v), max(u, v), d) for u, v, d in g.edges(data=True)),
            key=lambda t: (t[0], t[1]),
        )
    )
    return h


def contract_degree_two(
    g: nx.Graph, keep: set[int], rgraph: RasterGraph | None = None
) -> tuple[nx.Graph, int]:
    """Contract non-terminal degree-2 nodes (summing length, routing weight and cells).

    Nodes whose contraction would create a parallel edge are kept. Returns the contracted
    graph and the number of contracted nodes.
    """
    g = g.copy()
    count = 0
    changed = True
    while changed:
        changed = False
        for n in sorted(g.nodes):
            if n in keep or g.degree(n) != 2:
                continue
            a, b = sorted(g.neighbors(n))
            if g.has_edge(a, b):
                continue
            d1, d2 = g.edges[a, n], g.edges[n, b]
            c1 = d1["cells"] if d1["cells"][-1] == n else d1["cells"][::-1]  # a ... n
            c2 = d2["cells"] if d2["cells"][0] == n else d2["cells"][::-1]  # n ... b
            g.remove_node(n)
            g.add_edge(
                a,
                b,
                length=d1["length"] + d2["length"],
                routing_weight=d1["routing_weight"] + d2["routing_weight"],
                cells=c1 + c2[1:],
            )
            count += 1
            changed = True
    return g, count


def prune_candidate_graph(
    g: nx.Graph,
    keep: set[int],
    raster: CostRaster,
    area_limit: float = 50e6,
    min_nodes: int = 3,
    max_nodes: int = 6,
    max_rounds: int = 100,
) -> tuple[nx.Graph, dict[str, Any]]:
    """Remove small cycles, dangling junction branches and degree-2 junctions.

    Each round: compute a minimum cycle basis (routed length weights; deterministic for the
    canonically ordered graph); for cycle sizes ``min_nodes..max_nodes`` in increasing order
    and cycles in increasing area, remove the longest edge of every cycle whose node-polygon
    area (m^2) is below ``area_limit`` and whose edges are all still present; then remove
    non-terminal leaves repeatedly and contract non-terminal degree-2 nodes. Rounds repeat
    until nothing changes or ``max_rounds`` is reached. Removing an edge of an intact cycle
    never disconnects the graph, so terminal connectivity is preserved.
    """
    u = raster.metres_per_unit
    g = _canonical(g)
    removed_cycle_edges: list[tuple[int, int, float]] = []
    leaves_removed = contracted = 0
    rounds = 0
    converged = False
    while rounds < max_rounds:
        rounds += 1
        changed = False
        basis = nx.minimum_cycle_basis(g, weight="length")
        by_size: dict[int, list[tuple[float, list[int]]]] = {}
        for cyc in basis:
            if not (min_nodes <= len(cyc) <= max_nodes):
                continue
            oc = _ordered_cycle(g, cyc)
            if oc is None:
                continue
            area = _polygon_area([_xy(raster, n) for n in oc]) * u * u
            by_size.setdefault(len(oc), []).append((area, oc))
        for size in sorted(by_size):
            for area, oc in sorted(by_size[size], key=lambda t: (t[0], sorted(t[1]))):
                if area >= area_limit:
                    break
                es = [(oc[i], oc[(i + 1) % len(oc)]) for i in range(len(oc))]
                if not all(g.has_edge(*e) for e in es):
                    continue
                e = max(es, key=lambda e: (g.edges[e]["length"], -min(e), -max(e)))
                removed_cycle_edges.append((min(e), max(e), g.edges[e]["length"]))
                g.remove_edge(*e)
                changed = True
        while True:
            leaves = [n for n in g if g.degree(n) <= 1 and n not in keep]
            if not leaves:
                break
            g.remove_nodes_from(leaves)
            leaves_removed += len(leaves)
            changed = True
        g, k = contract_degree_two(g, keep)
        contracted += k
        changed = changed or k > 0
        g = _canonical(g)
        if not changed:
            converged = True
            break
    for a, b in g.edges:
        g.edges[a, b]["euclidean"] = (
            float(np.hypot(*np.subtract(_xy(raster, a), _xy(raster, b)))) * u
        )
    return g, {
        "pruning_rounds": rounds,
        "pruning_converged": converged,
        "cycle_edges_removed": len(removed_cycle_edges),
        "cycle_edges_removed_length_m": sum(t[2] for t in removed_cycle_edges),
        "dangling_nodes_removed": leaves_removed,
        "junctions_contracted": contracted,
    }


def build_candidate_network(
    raster: CostRaster | RasterGraph,
    terminals: Terminals,
    config: RoutingConfig | None = None,
) -> CandidateNetwork:
    """Construct the candidate network for a set of terminals on a cost raster.

    Raises:
        CandidateNetworkError: if terminals cannot be connected (unreachable raster
            regions, or a disconnected candidate graph when ``connect_components`` is off).
    """
    cfg = config or RoutingConfig()
    rgraph = (
        raster
        if isinstance(raster, RasterGraph)
        else build_raster_graph(raster, cfg.invalid_cells, cfg.fallback_cost)
    )
    r = rgraph.raster
    w = r.shape[1]
    snap = snap_points(rgraph, terminals.x, terminals.y, cfg.max_snap_distance)
    cells = (snap.rows * w + snap.cols).astype(np.int64)
    term_node = {t: int(c) for t, c in zip(terminals.ids, cells, strict=True)}
    sink_node = term_node[terminals.sink]
    term_supply = {
        t: (term_node[t], 0.0 if t == terminals.sink else float(q))
        for t, q in zip(terminals.ids, terminals.supply, strict=True)
    }
    sx, sy = r.cell_centres(snap.rows, snap.cols)
    snapping = [
        {
            "id": t,
            "x": float(x0),
            "y": float(y0),
            "x_snapped": float(x1),
            "y_snapped": float(y1),
            "node": int(c),
            "distance_m": float(dd),
            # inside a passable cell: ordinary snapping to its centre; otherwise the point
            # lies outside the valid coverage and is relocated to the nearest passable cell
            "relocated": bool(mv),
        }
        for t, x0, y0, x1, y1, c, dd, mv in zip(
            terminals.ids,
            terminals.x,
            terminals.y,
            sx,
            sy,
            cells,
            snap.distance,
            snap.moved,
            strict=True,
        )
    ]
    nodes = sorted(set(cells.tolist()))
    pos = np.array([_xy(r, c) for c in nodes])
    pairs = nearest_pairs(pos[:, 0], pos[:, 1], cfg.neighbours)
    paths, unreachable = least_cost_paths(rgraph, nodes, pairs, cfg.max_simultaneous_sources)
    keep = set(nodes)
    added_connections: list[tuple[int, int]] = []

    def build():
        merged, mstats = merge_paths(rgraph, list(paths.values()), keep)
        merged.add_nodes_from(n for n in keep if n not in merged)
        pruned, pstats = prune_candidate_graph(
            merged,
            keep,
            r,
            cfg.cycle_area_limit,
            cfg.cycle_min_nodes,
            cfg.cycle_max_nodes,
            cfg.max_pruning_rounds,
        )
        pruned.add_nodes_from(n for n in keep if n not in pruned)
        return merged, pruned, {**mstats, **pstats}

    merged, g, stats = build()
    while not nx.is_connected(g):
        comps = sorted(
            (sorted(c & keep) for c in nx.connected_components(g)),
            key=lambda c: (sink_node not in c, c),
        )
        if not cfg.connect_components:
            ids = {n: [t for t, m in term_node.items() if m == n] for n in keep}
            desc = "; ".join(
                f"component {i}: " + ", ".join(str(t) for n in c for t in ids[n])
                for i, c in enumerate(comps)
            )
            raise CandidateNetworkError(
                f"candidate network is disconnected into {len(comps)} components "
                f"({len(unreachable)} proposed pairs unreachable on the raster). {desc}. "
                "Increase 'neighbours' or enable 'connect_components'."
            )
        # join the sink component to the closest other component by a least-cost path
        main = comps[0]
        idx = {n: i for i, n in enumerate(nodes)}
        cand = []
        for other in comps[1:]:
            for a in main:
                for b in other:
                    d = float(np.hypot(*(pos[idx[a]] - pos[idx[b]])))
                    cand.append((d, min(idx[a], idx[b]), max(idx[a], idx[b])))
        done = False
        for _, i, j in sorted(cand):
            p, unr = least_cost_paths(rgraph, nodes, [(i, j)])
            if p:
                paths.update(p)
                added_connections.append((nodes[i], nodes[j]))
                done = True
                break
        if not done:
            raise CandidateNetworkError(
                "terminals lie in raster regions that are not connected by passable cells"
            )
        merged, g, stats = build()
    for n in g.nodes:
        x, y = _xy(r, n)
        tids = sorted((t for t, m in term_node.items() if m == n), key=repr)
        g.nodes[n].update(
            x=x,
            y=y,
            supply=0.0 if n == sink_node else sum(term_supply[t][1] for t in tids),
            terminals=tids,
            kind="sink" if n == sink_node else ("emitter" if tids else "junction"),
        )
    diag = {
        "sink_id": terminals.sink,
        "terminal_supply": term_supply,
        "n_terminals": len(terminals.ids),
        "n_terminal_nodes": len(nodes),
        "shared_terminal_cells": len(terminals.ids) - len(nodes),
        "terminal_snapping": snapping,
        "relocated_terminals": [s_["id"] for s_ in snapping if s_["relocated"]],
        "omitted_connection_length_m": float(
            sum(s_["distance_m"] for s_ in snapping if s_["relocated"])
        ),
        "proposed_pairs": len(pairs),
        "routed_pairs": len(paths),
        "unreachable_pairs": len(unreachable),
        "connections_added": added_connections,
        "merged_nodes": merged.number_of_nodes(),
        "merged_edges": merged.number_of_edges(),
        "candidate_nodes": g.number_of_nodes(),
        "candidate_edges": g.number_of_edges(),
        "candidate_length_m": float(g.size("length")),
        "raster_graph_edges": rgraph.n_edges,
        **stats,
    }
    return CandidateNetwork(g, sink_node, term_node, r, paths, diag)


def edge_coordinates(net_raster: CostRaster, cells: Sequence[int]) -> np.ndarray:
    """Cell-centre coordinates (CRS units) of a routed cell chain, shape (n, 2)."""
    c = np.asarray(cells, dtype=np.int64)
    w = net_raster.shape[1]
    x, y = net_raster.cell_centres(c // w, c % w)
    return np.column_stack([x, y])
