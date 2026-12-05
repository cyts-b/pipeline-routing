"""Least-cost paths on sparse raster graphs and nearest-neighbour path proposals.

Paths are computed with Dijkstra's algorithm (``scipy.sparse.csgraph.dijkstra``) from one
source at a time. Requests are grouped by source and unordered pairs are deduplicated, so
each pair is routed once. Only the distance and predecessor arrays of the sources being
processed are held in memory; no all-pairs matrix is formed.

Tie-breaking: when several paths have equal routing weight, the returned path is the one
recorded by SciPy's Dijkstra implementation for the chosen source. It is deterministic for
identical inputs and SciPy versions but can differ from other implementations (for example
NetworkX) and between the two directions of a pair. Every unordered pair ``(i, j)`` with
``i < j`` is routed from terminal ``i`` to terminal ``j``, so the selected path does not
depend on the other requested pairs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.csgraph import dijkstra

from .raster import RasterGraph, path_length


@dataclass
class RoutedPath:
    """A least-cost raster path between two terminals."""

    source: int
    target: int
    cells: np.ndarray
    """Flat cell indices from source cell to target cell."""
    routing_weight: float
    """Accumulated routing weight (cost multiplier x metre)."""
    length: float
    """Physical length (m) through the cell centres."""


def nearest_pairs(x, y, k: int) -> list[tuple[int, int]]:
    """Unordered pairs (i < j) of each point with its ``k`` nearest others (Euclidean).

    ``k`` is capped at ``n - 1``. Distance ties are resolved by point index. Pairs are
    returned once, sorted.
    """
    pts = np.column_stack([np.asarray(x, dtype=float), np.asarray(y, dtype=float)])
    n = len(pts)
    if n < 2:
        return []
    k = min(k, n - 1)
    d = np.hypot(pts[:, None, 0] - pts[None, :, 0], pts[:, None, 1] - pts[None, :, 1])
    np.fill_diagonal(d, np.inf)
    pairs = set()
    for i in range(n):
        order = np.argsort(d[i], kind="stable")[:k]
        for j in order:
            pairs.add((min(i, int(j)), max(i, int(j))))
    return sorted(pairs)


def _assign_sources(pairs: list[tuple[int, int]]) -> dict[int, list[int]]:
    """Group pairs by source: every pair (i, j), i < j, is routed from terminal i.

    A fixed direction makes the choice among equal-cost paths independent of which other
    pairs are requested.
    """
    groups: dict[int, list[int]] = {}
    for a, b in pairs:
        groups.setdefault(a, []).append(b)
    return groups


def least_cost_paths(
    rgraph: RasterGraph,
    cells: np.ndarray | list[int],
    pairs: list[tuple[int, int]],
    max_simultaneous_sources: int = 1,
) -> tuple[dict[tuple[int, int], RoutedPath], list[tuple[int, int]]]:
    """Least-cost paths between terminal cells.

    Args:
        rgraph: Sparse raster routing graph.
        cells: Flat cell index per terminal.
        pairs: Unordered terminal index pairs to route.
        max_simultaneous_sources: Sources solved per Dijkstra call (memory bound:
            about 12 bytes per raster cell and source).

    Returns:
        ``(paths, unreachable)``: paths keyed by the sorted pair, and the pairs without a
        path (disconnected passable regions).
    """
    cells = np.asarray(cells, dtype=np.int64)
    pairs = sorted({(min(a, b), max(a, b)) for a, b in pairs if a != b})
    groups = _assign_sources(pairs)
    sources = sorted(groups)
    out: dict[tuple[int, int], RoutedPath] = {}
    unreachable: list[tuple[int, int]] = []
    m = rgraph.matrix
    for start in range(0, len(sources), max_simultaneous_sources):
        batch = sources[start : start + max_simultaneous_sources]
        dist, pred = dijkstra(m, directed=True, indices=cells[batch], return_predecessors=True)
        dist = np.atleast_2d(dist)
        pred = np.atleast_2d(pred)
        for row, s in enumerate(batch):
            sc = int(cells[s])
            for t in groups[s]:
                tc = int(cells[t])
                key = (min(s, t), max(s, t))
                if sc == tc:
                    p = np.array([sc], dtype=np.int64)
                    out[key] = RoutedPath(s, t, p, 0.0, 0.0)
                    continue
                if not np.isfinite(dist[row, tc]):
                    unreachable.append(key)
                    continue
                p = [tc]
                pr = pred[row]
                while p[-1] != sc:
                    p.append(int(pr[p[-1]]))
                path = np.array(p[::-1], dtype=np.int64)
                out[key] = RoutedPath(
                    s, t, path, float(dist[row, tc]), path_length(rgraph.raster, path)
                )
        del dist, pred
    return out, sorted(unreachable)
