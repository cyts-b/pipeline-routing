"""Matplotlib figures of cost rasters, candidate networks and optimised networks.

Plotting is separate from computation; every function draws on a Matplotlib ``Axes`` and
returns it. Coordinates are shown in the raster CRS (km). Use :func:`save` to write
figures without an interactive display.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

from .candidate import CandidateNetwork, edge_coordinates  # noqa: E402
from .optimise import OptimisationResult  # noqa: E402
from .raster import CostRaster  # noqa: E402


def _extent_km(r: CostRaster) -> tuple[float, float, float, float]:
    xmin, ymin, xmax, ymax = r.bounds()
    u = r.metres_per_unit / 1000.0
    return xmin * u, xmax * u, ymin * u, ymax * u


def _north_up(v: np.ndarray, r: CostRaster) -> np.ndarray:
    if r.transform.e > 0:
        v = v[::-1, :]
    if r.transform.a < 0:
        v = v[:, ::-1]
    return v


def plot_cost_raster(r: CostRaster, ax=None, cmap: str = "magma_r", colorbar: bool = True):
    """Cost multiplier raster (log colour scale); invalid cells blank."""
    ax = ax or plt.subplots(figsize=(7, 6))[1]
    v = _north_up(np.where(r.valid_mask(), r.values, np.nan), r)
    finite = v[np.isfinite(v)]
    im = ax.imshow(
        v,
        extent=_extent_km(r),
        origin="upper",
        cmap=cmap,
        norm=LogNorm(vmin=max(finite.min(), 1e-3), vmax=finite.max()),
        interpolation="nearest",
    )
    if colorbar:
        plt.colorbar(im, ax=ax, shrink=0.8, label="cost multiplier (-)")
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_aspect("equal")
    return ax


def _edge_lines(net: CandidateNetwork, g):
    u = net.raster.metres_per_unit / 1000.0
    for a, b, d in g.edges(data=True):
        xy = (
            edge_coordinates(net.raster, d["cells"]) * u
            if "cells" in d
            else np.array([[g.nodes[a]["x"], g.nodes[a]["y"]], [g.nodes[b]["x"], g.nodes[b]["y"]]])
            * u
        )
        yield a, b, d, xy


def plot_terminals(net: CandidateNetwork, ax, supply_scale: float = 2e-5):
    """Emitters (size by supply) and the sink."""
    u = net.raster.metres_per_unit / 1000.0
    g = net.graph
    em = [n for n, d in g.nodes(data=True) if d.get("kind") == "emitter"]
    ax.scatter(
        [g.nodes[n]["x"] * u for n in em],
        [g.nodes[n]["y"] * u for n in em],
        s=[max(g.nodes[n]["supply"] * supply_scale, 8) for n in em],
        c="tab:blue",
        edgecolor="k",
        lw=0.5,
        zorder=5,
        label="emitter (size ~ supply)",
    )
    s = g.nodes[net.sink]
    ax.scatter(
        [s["x"] * u],
        [s["y"] * u],
        marker="*",
        s=220,
        c="gold",
        edgecolor="k",
        zorder=6,
        label="sink",
    )
    return ax


def plot_candidate_network(
    net: CandidateNetwork, ax=None, raster: bool = True, paths: bool = False
):
    """Candidate graph edges (and optionally the proposed least-cost paths) over the raster."""
    ax = ax or plt.subplots(figsize=(7, 6))[1]
    if raster:
        plot_cost_raster(net.raster, ax, colorbar=False, cmap="Greys")
    u = net.raster.metres_per_unit / 1000.0
    if paths:
        w = net.raster.shape[1]
        for p in net.paths.values():
            x, y = net.raster.cell_centres(p.cells // w, p.cells % w)
            ax.plot(x * u, y * u, c="tab:orange", lw=0.6, alpha=0.6)
    for _, _, _, xy in _edge_lines(net, net.graph):
        ax.plot(xy[:, 0], xy[:, 1], c="tab:red", lw=1.0)
    plot_terminals(net, ax)
    ax.set_title(
        f"candidate network: {net.graph.number_of_nodes()} nodes, "
        f"{net.graph.number_of_edges()} edges"
    )
    return ax


def plot_network(
    net: CandidateNetwork,
    result: OptimisationResult,
    ax=None,
    tree: str = "final",
    width_by: str = "diameter",
    raster: bool = True,
):
    """Initial or optimised tree; line width by diameter or flow; zero-flow edges dashed."""
    ax = ax or plt.subplots(figsize=(7, 6))[1]
    if raster:
        plot_cost_raster(net.raster, ax, colorbar=False, cmap="Greys")
    g = result.final_tree if tree == "final" else result.initial_tree
    ev = result.evaluation if tree == "final" else None
    flows = {frozenset((e.u, e.v)): e for e in ev.edges} if ev else {}
    if width_by == "diameter" and ev is not None and not ev.has_diameters:
        width_by = "flow"  # cost model without diameters
    vmax = max([getattr(e, width_by) for e in flows.values()], default=1.0) or 1.0
    for a, b, _, xy in _edge_lines(net, g):
        e = flows.get(frozenset((a, b)))
        if e is None:
            ax.plot(xy[:, 0], xy[:, 1], c="tab:green", lw=1.2)
        elif e.flow == 0:
            ax.plot(xy[:, 0], xy[:, 1], c="0.4", lw=0.6, ls="--")
        else:
            ax.plot(
                xy[:, 0],
                xy[:, 1],
                c="tab:red",
                lw=0.8 + 4.5 * getattr(e, width_by) / vmax,
                solid_capstyle="round",
            )
    plot_terminals(net, ax)
    cost = result.final_cost if tree == "final" else result.initial_cost
    ax.set_title(
        f"{'optimised network' if tree == 'final' else 'initial spanning tree'}: "
        f"{cost / 1e6:,.1f} M (cost units)"
    )
    return ax


def plot_convergence(results: dict[str, OptimisationResult], ax=None):
    """Objective versus evaluation count along the search history."""
    ax = ax or plt.subplots(figsize=(6, 4))[1]
    for label, r in results.items():
        ev, c = [0], [r.initial_cost]
        offset = {"A": 0, "B": r.evaluations_a}
        for h in r.history[1:]:
            st = h["stage"]
            base = offset.get(st, r.evaluations_a)
            ev.append(base + h["evaluations_in_stage"])
            c.append(h["cost"])
        ev.append(r.evaluations)
        c.append(r.final_cost)
        ax.step(ev, np.array(c) / 1e6, where="post", label=label)
    ax.set_xlabel("cost evaluations")
    ax.set_ylabel("construction cost (M)")
    ax.legend()
    return ax


def plot_scenario_costs(
    labels: Sequence[str], costs: Sequence[float], lengths: Sequence[float], ax=None
):
    """Bar chart of total construction cost with built length annotations."""
    ax = ax or plt.subplots(figsize=(6, 4))[1]
    bars = ax.bar(labels, np.asarray(costs) / 1e9, color="tab:blue")
    for b, ln in zip(bars, lengths, strict=True):
        ax.annotate(
            f"{ln / 1000:,.0f} km",
            (b.get_x() + b.get_width() / 2, b.get_height()),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylabel("construction cost (bn)")
    return ax


def save(fig_or_ax, path: str | Path, dpi: int = 150) -> None:
    """Save a figure (or the figure of an Axes) and close it."""
    fig = (
        fig_or_ax.figure
        if hasattr(fig_or_ax, "figure") and not hasattr(fig_or_ax, "savefig")
        else fig_or_ax
    )
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
