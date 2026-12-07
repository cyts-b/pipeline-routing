"""Generate the documentation figures (``docs/figures``) from repository data and results.

Usage (from the repository root)::

    uv run pipeline-routing example --out outputs/example          # synthetic workflow
    uv run python case_studies/germany/run_case_study.py           # German scenarios
    uv run python figures/make_figures.py [--only fig01 fig05 ...]

Figures 1-7, 10 and 12 use the scenario outputs in ``outputs/``; figure 3 recomputes the
construction steps of one candidate network; figures 8, 9 and 11 use the benchmark tables
in ``case_studies/germany/results`` (optimisation and sensitivity experiments described in
``docs/optimisation.md`` and ``docs/geographical_sensitivity.md``). Every figure is written as
PNG (300 dpi) and PDF.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).parent))
import style as S  # noqa: E402

OUT = S.ROOT / "outputs"
GER = OUT / "germany"
SYN = OUT / "example"
GROUPS = {
    "clinker": "36 cement clinker installations",
    "cement_lime": "81 cement clinker and lime installations",
}
SINK_ORDER = ["dornum", "zevenaar_elten", "lubmin"]


# ------------------------------------------------------------------ data access
def surface():
    """Default German cost surface (built from the packaged data)."""
    import tomllib

    from pipeline_routing.surface import build_cost_surface_from_config

    with open(S.CASE / "surface.toml", "rb") as fh:
        table = tomllib.load(fh)["surface"]
    return build_cost_surface_from_config(table, S.DATA), table


def scenario(name: str) -> dict:
    d = GER / name
    if not (d / "summary.json").exists():
        raise SystemExit(f"missing {d}; run case_studies/germany/run_case_study.py first")
    g = d / "network.gpkg"
    return {
        "summary": json.loads((d / "summary.json").read_text()),
        "net": gpd.read_file(g, layer="optimised_network"),
        "cand": gpd.read_file(g, layer="candidate_edges"),
        "terms": pd.read_csv(d / "terminals.csv", dtype={"id": str}),
        "marginal": pd.read_csv(d / "marginal_costs.csv", dtype={"emitter": str}),
    }


def all_emitters() -> pd.DataFrame:
    from pipeline_routing.io import read_points

    return read_points(
        S.DATA / "emitters_cement_lime.csv",
        "number",
        "lon_used",
        "lat_used",
        "EPSG:4326",
        "EPSG:31468",
        "em_mean",
    )


def all_sinks() -> pd.DataFrame:
    from pipeline_routing.io import read_points

    s = read_points(
        S.DATA / "sinks.csv", "node_id", "x_epsg31468", "y_epsg31468", "EPSG:31468", "EPSG:31468"
    )
    return s[s["id"].isin(list(S.SINKS))]


# ------------------------------------------------------------------ figure 1
def fig01():
    surf, _ = surface()
    r = surf.raster
    v = S.north_up(np.where(r.valid_mask(), r.values, np.nan), r)
    fig, ax = plt.subplots(figsize=(4.6, 5.6))
    im = ax.imshow(
        v,
        extent=S.raster_extent_km(r),
        origin="upper",
        cmap="Purples",
        norm=LogNorm(vmin=0.25, vmax=1e3),
        interpolation="nearest",
        zorder=1,
    )
    S.draw_borders(ax)
    em = all_emitters()
    sk = all_sinks().assign(supply=0.0)
    S.draw_terminals(ax, pd.concat([em, sk], ignore_index=True), size_scale=1.2e-5)
    S.map_axes(ax, ticks=True)
    cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02, extend="max")
    cb.set_label("Construction cost multiplier (–), log scale")
    cb.ax.tick_params(labelsize=7)
    S.terminal_legend(ax, loc="upper left", lime=True)
    ax.set_title("Construction cost surface (600 m) and demonstration sites")
    return S.save(fig, "fig01_cost_surface")


# ------------------------------------------------------------------ figure 2
def _component_masks():
    """Factor fields of the individual surface components (via the public surface API)."""
    import copy

    from pipeline_routing.surface import build_cost_surface_from_config

    _, table = surface()
    base_t = {k: v for k, v in table.items() if k not in ("layers", "slope_dn", "slope")}
    base = build_cost_surface_from_config({**base_t, "layers": []}, S.DATA).raster.values
    out = {"base": base}
    for lay in table["layers"]:
        t = copy.deepcopy(base_t)
        t["layers"] = [lay]
        out[lay["name"]] = build_cost_surface_from_config(t, S.DATA).raster.values / base
    t = copy.deepcopy(table)
    t["layers"] = []
    out["slope"] = build_cost_surface_from_config(t, S.DATA).raster.values / base
    return out


def fig02():
    surf, _ = surface()
    r = surf.raster
    m = _component_masks()
    ext = S.raster_extent_km(r)
    dom = np.isfinite(m["base"])
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 6.3))
    grey = np.where(dom, 0.0, np.nan)

    def bg(ax):
        ax.imshow(
            S.north_up(grey, r),
            extent=ext,
            cmap=ListedColormap(["#efefef"]),
            interpolation="nearest",
            zorder=0,
        )

    def show(ax, mask, color):
        ax.imshow(
            S.north_up(np.where(mask & dom, 1.0, np.nan), r),
            extent=ext,
            cmap=ListedColormap([color]),
            interpolation="nearest",
            zorder=1,
        )

    def cbar(ax, im, label, ticks=None):
        cax = ax.inset_axes([0.55, 0.06, 0.40, 0.028])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=ticks)
        cb.ax.tick_params(labelsize=5.5, length=2, pad=1)
        cb.ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        cb.ax.xaxis.set_minor_formatter(plt.NullFormatter())
        cb.set_label(label, fontsize=6, labelpad=2)
        cb.ax.xaxis.set_label_position("top")
        cb.outline.set_linewidth(0.4)

    def legend(ax, items):
        ax.legend(
            handles=[Patch(color=c, label=t) for t, c in items],
            loc="upper left",
            fontsize=6,
            frameon=True,
            framealpha=0.85,
            edgecolor="none",
            borderaxespad=0.3,
        )

    ax = axs[0, 0]
    vals = [1, 4, 9, 16, 25, 36]
    cmap = plt.get_cmap("Oranges", 6)
    norm = BoundaryNorm([0.5, 2, 6, 12, 20, 30, 40], cmap.N)
    im = ax.imshow(
        S.north_up(m["base"], r), extent=ext, cmap=cmap, norm=norm, interpolation="nearest"
    )
    cbar(ax, im, "factor = class²", vals)
    ax.set_title("a  Population (Zensus 2011)", loc="left")
    ax = axs[0, 1]
    bg(ax)
    show(ax, m["existing_pipelines"] < 1, S.SERIES[2])
    legend(ax, [("Gas pipelines ≥ 350 mm (×0.25)", S.SERIES[2])])
    ax.set_title("b  Existing pipelines", loc="left")
    ax = axs[0, 2]
    bg(ax)
    show(ax, (m["roads"] > 1) | (m["railways"] > 1), S.SERIES[1])
    show(ax, (m["rivers"] > 1) | (m["lakes"] > 1), S.SERIES[0])
    legend(
        ax,
        [
            ("Major roads, railways (×3)", S.SERIES[1]),
            ("Rivers, lakes, estuaries (×10)", S.SERIES[0]),
        ],
    )
    ax.set_title("c  Transport infrastructure, water", loc="left")
    ax = axs[1, 0]
    bg(ax)
    show(ax, m["protected_areas"] > 1, "#8cc084")
    show(ax, m["national_parks"] > 1, "#1b7837")
    legend(ax, [("Designated areas (×10)", "#8cc084"), ("National parks (×30)", "#1b7837")])
    ax.set_title("d  Protected areas (CDDA)", loc="left")
    ax = axs[1, 1]
    bg(ax)
    sl = np.where(dom & (m["slope"] > 1.0001), m["slope"], np.nan)
    im = ax.imshow(
        S.north_up(sl, r),
        extent=ext,
        cmap="Greys",
        norm=LogNorm(vmin=1, vmax=20),
        interpolation="nearest",
        zorder=1,
    )
    cbar(ax, im, "slope factor (1–20, log)", [1, 2, 5, 10, 20])
    ax.set_title("e  Slope (EU-DEM)", loc="left")
    ax = axs[1, 2]
    im = ax.imshow(
        S.north_up(np.where(r.valid_mask(), r.values, np.nan), r),
        extent=ext,
        cmap="Purples",
        norm=LogNorm(vmin=0.25, vmax=1e3),
        interpolation="nearest",
    )
    cbar(ax, im, "multiplier (log)", [1, 10, 100, 1000])
    ax.set_title("f  Combined surface", loc="left")
    for ax in axs.flat:
        S.draw_borders(ax, lw=0.3)
        S.map_axes(ax, scalebar=False)
    S.scale_bar(axs[1, 0])
    fig.subplots_adjust(wspace=0.04, hspace=0.1)
    return S.save(fig, "fig02_cost_components")


# ------------------------------------------------------------------ figure 3
def fig03():
    """Construction of one candidate network, shown for a regional window."""
    from pipeline_routing.candidate import (
        build_candidate_network,
        merge_paths,
        prune_candidate_graph,
    )
    from pipeline_routing.config import RoutingConfig
    from pipeline_routing.io import terminals_from_frames
    from pipeline_routing.raster import build_raster_graph

    surf, _ = surface()
    r = surf.raster
    em = all_emitters()
    em = em[em["activity"] == "Production of cement clinker"]
    sk = all_sinks()
    sink = sk[sk["id"] == "803013"].iloc[0]
    cfg = RoutingConfig()
    rg = build_raster_graph(r)
    net = build_candidate_network(rg, terminals_from_frames(em, sink), cfg)
    keep = set(net.terminal_nodes.values())
    merged, _ = merge_paths(rg, list(net.paths.values()), keep)
    pruned, pst = prune_candidate_graph(
        merged,
        keep,
        r,
        cfg.cycle_area_limit,
        cfg.cycle_min_nodes,
        cfg.cycle_max_nodes,
        cfg.max_pruning_rounds,
    )
    window = (4230, 4450, 5560, 5780)
    w = r.shape[1]

    def cells_xy(cells):
        x, y = r.cell_centres(np.asarray(cells) // w, np.asarray(cells) % w)
        return x / 1e3, y / 1e3

    def inside(cells):
        x, y = cells_xy(cells)
        return np.any((x > window[0]) & (x < window[1]) & (y > window[2]) & (y < window[3]))

    kept_cells = set()
    for _, _, d in pruned.edges(data=True):
        kept_cells.update(d["cells"])
    removed = [
        d
        for _, _, d in merged.edges(data=True)
        if np.mean([c in kept_cells for c in d["cells"][1:-1]] or [1.0]) < 0.5
    ]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 7.4))
    axs = axs.ravel()
    base = S.north_up(np.where(r.valid_mask(), r.values, np.nan), r)
    n_pairs = len(net.paths)
    titles = [
        "a  Least-cost paths",
        "b  Merged routes and junctions",
        "c  Small-cycle pruning",
        "d  Contracted candidate graph",
    ]
    for i, ax in enumerate(axs):
        ax.imshow(
            base,
            extent=S.raster_extent_km(r),
            cmap="Greys",
            norm=LogNorm(0.25, 1e3),
            interpolation="nearest",
            alpha=0.3,
            zorder=0,
        )
        ax.set_title(titles[i], loc="left")
    for p in net.paths.values():
        if inside(p.cells):
            x, y = cells_xy(p.cells)
            axs[0].plot(x, y, color=S.SERIES[1], lw=0.7, alpha=0.6, zorder=2)
    for gax, g in ((axs[1], merged), (axs[2], pruned)):
        for _, _, d in g.edges(data=True):
            if inside(d["cells"]):
                x, y = cells_xy(d["cells"])
                gax.plot(x, y, color=S.INK2, lw=0.8, zorder=2)
    for d in removed:
        if inside(d["cells"]):
            x, y = cells_xy(d["cells"])
            axs[2].plot(x, y, color=S.SERIES[4], lw=1.4, zorder=3)
    junc = [n for n in merged.nodes if n not in keep and merged.degree(n) != 2]
    x, y = cells_xy(sorted(junc))
    axs[1].scatter(x, y, s=7, color=S.INK, zorder=4, linewidths=0)
    for _, _, d in net.graph.edges(data=True):
        if inside(d["cells"]):
            x, y = cells_xy(d["cells"])
            axs[3].plot(x, y, color=S.NETWORK, lw=0.9, zorder=2)
    gj = [n for n, d in net.graph.nodes(data=True) if d["kind"] == "junction"]
    x, y = cells_xy(sorted(gj))
    axs[3].scatter(x, y, s=9, color=S.INK, zorder=4, linewidths=0)
    t = net.diagnostics["terminal_snapping"]
    tx = np.array([s_["x_snapped"] for s_ in t]) / 1e3
    ty = np.array([s_["y_snapped"] for s_ in t]) / 1e3
    for ax in axs:
        ax.scatter(tx, ty, s=18, facecolor="white", edgecolor=S.INK, lw=0.7, zorder=5)
        S.map_axes(ax, window)
    handles = [
        Line2D([], [], color=S.SERIES[1], lw=1, label=f"least-cost path ({n_pairs} pairs, k = 14)"),
        Line2D([], [], color=S.INK2, lw=1, label="merged route chain"),
        Line2D(
            [],
            [],
            color=S.SERIES[4],
            lw=1.4,
            label=f"removed by pruning ({pst['cycle_edges_removed']} cycle edges in total)",
        ),
        Line2D(
            [],
            [],
            color=S.NETWORK,
            lw=1,
            label=f"candidate edge ({net.graph.number_of_edges()} in total)",
        ),
        Line2D([], [], marker="o", ls="", mfc="white", mec=S.INK, ms=5, label="emitter"),
        Line2D([], [], marker="o", ls="", color=S.INK, ms=3, label="junction"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.text(
        0.5,
        -0.035,
        f"36 cement clinker installations, destination Dornum; window of "
        f"220 km × 220 km.\nFull network: {merged.number_of_nodes()} merged nodes, "
        f"{net.graph.number_of_nodes()} candidate nodes.",
        ha="center",
        fontsize=7,
        color=S.INK2,
    )
    fig.subplots_adjust(wspace=0.06, hspace=0.12, bottom=0.1)
    return S.save(fig, "fig03_candidate_construction")


# ------------------------------------------------------------------ figure 4
def fig04():
    from pipeline_routing.raster import load_cost_raster

    if not (SYN / "ab" / "network.gpkg").exists():
        raise SystemExit(
            "missing outputs/example; run `pipeline-routing example --out outputs/example`"
        )
    r = load_cost_raster(SYN / "cost_raster.tif")
    ext = S.raster_extent_km(r)
    v = S.north_up(np.where(r.valid_mask(), r.values, np.nan), r)
    g = SYN / "ab" / "network.gpkg"
    cand = gpd.read_file(g, layer="candidate_edges")
    init = gpd.read_file(g, layer="initial_tree")
    opt = gpd.read_file(g, layer="optimised_network")
    nodes = gpd.read_file(g, layer="nodes")
    summ = json.loads((SYN / "summary.json").read_text())
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.1))
    axs = axs.ravel()
    norm = LogNorm(vmin=0.25, vmax=max(float(np.nanmax(v)), 10.0))
    for i, ax in enumerate(axs):
        ax.imshow(
            v,
            extent=ext,
            cmap="Purples" if i == 0 else "Greys",
            norm=norm,
            interpolation="nearest",
            alpha=1.0 if i == 0 else 0.3,
        )
    cax = axs[0].inset_axes([0.62, 0.06, 0.30, 0.035])
    cb = fig.colorbar(axs[0].images[0], cax=cax, orientation="horizontal", ticks=[0.25, 1, 10])
    cb.ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}"))
    cb.ax.xaxis.set_minor_formatter(plt.NullFormatter())
    cb.ax.tick_params(labelsize=5.5, length=2, pad=1)
    cb.set_label("cost multiplier (log)", fontsize=6, labelpad=2)
    cb.ax.xaxis.set_label_position("top")
    S.draw_lines(axs[1], cand, color=S.INK2, lw=0.8)
    S.draw_lines(axs[2], init, color=S.SERIES[0], lw=1.0)
    built = opt[opt["flow_t_per_year"] > 0]
    S.draw_lines(axs[3], built, widths=S.diameter_width(built["diameter_m"], 0.5), color=S.NETWORK)
    ab = summ["a+b"]
    titles = [
        "a  Constraints, corridor and terminals",
        f"b  Candidate graph ({len(nodes)} nodes, {len(cand)} edges)",
        f"c  Initial spanning tree: {ab['initial_cost'] / 1e6:.2f} M EUR",
        f"d  Optimised network (A+B): {ab['final_cost'] / 1e6:.2f} M EUR",
    ]
    em = nodes[nodes["kind"] == "emitter"]
    snk = nodes[nodes["kind"] == "sink"]
    for i, ax in enumerate(axs):
        ax.scatter(
            em.geometry.x / 1e3,
            em.geometry.y / 1e3,
            s=6 + em["supply_t_per_year"] * 1.5e-5,
            facecolor="white",
            edgecolor=S.INK,
            lw=0.6,
            zorder=5,
        )
        ax.scatter(
            snk.geometry.x / 1e3,
            snk.geometry.y / 1e3,
            marker="*",
            s=110,
            color=S.SERIES[0],
            edgecolor=S.INK,
            lw=0.6,
            zorder=6,
        )
        ax.set_title(titles[i], loc="left", fontsize=7.5)
        S.map_axes(ax, ext, scalebar=(i == 0))
    w, h = ext[1] - ext[0], ext[3] - ext[2]
    for txt, (fx, fy) in (
        ("river", (0.40, 0.88)),
        ("corridor (×0.25)", (0.78, 0.585)),
        ("NoData lake", (0.38, 0.40)),
        ("protected", (0.80, 0.48)),
        ("settlement", (0.23, 0.80)),
    ):
        axs[0].text(
            ext[0] + fx * w,
            ext[2] + fy * h,
            txt,
            fontsize=5.5,
            color=S.INK,
            ha="center",
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7),
        )
    fig.subplots_adjust(wspace=0.05, hspace=0.16)
    return S.save(fig, "fig04_synthetic_workflow")


# ------------------------------------------------------------------ figures 5, 6
def _network_maps(group: str, fname: str):
    scs = [scenario(f"{group}_{s}") for s in SINK_ORDER]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.55))
    for i, (ax, key, sc) in enumerate(zip(axs, SINK_ORDER, scs, strict=True)):
        S.draw_borders(ax, lw=0.35)
        S.draw_lines(ax, sc["cand"], color="#d9d9d9", lw=0.35, zorder=2)
        built = sc["net"][sc["net"]["flow_t_per_year"] > 0]
        S.draw_lines(ax, built, widths=S.diameter_width(built["diameter_m"]))
        S.draw_terminals(
            ax, sc["terms"], sink_id=S.SINK_KEYS[key], size_scale=8e-6, label_sinks=False
        )
        o = sc["summary"]["optimisation"]
        name = S.SINKS[S.SINK_KEYS[key]][0]
        ax.set_title(
            f"{'abc'[i]}  {name}\n{o['final_cost'] / 1e9:.2f} bn EUR, "
            f"{o['built_length_m'] / 1e3:,.0f} km built",
            loc="left",
            fontsize=7.5,
        )
        S.map_axes(ax)
    h = [
        Line2D([], [], color=S.NETWORK, lw=float(S.diameter_width(v)), label=f"{v:g} m")
        for v in (0.1, 0.3, 0.6)
    ]
    h.append(Line2D([], [], color="#d9d9d9", lw=0.8, label="candidate route"))
    h.append(
        Line2D(
            [], [], marker="o", ls="", mfc="white", mec=S.INK, ms=4, label="clinker installation"
        )
    )
    if group == "cement_lime":
        h.append(
            Line2D(
                [], [], marker="^", ls="", mfc="white", mec=S.INK, ms=4, label="lime installation"
            )
        )
    h.append(Line2D([], [], marker="*", ls="", color=S.INK2, mec=S.INK, ms=8, label="destination"))
    fig.legend(
        handles=h,
        loc="lower center",
        ncol=len(h),
        bbox_to_anchor=(0.5, 0.0),
        columnspacing=1.2,
        handlelength=1.8,
        fontsize=6.5,
    )
    fig.text(
        0.5,
        0.075,
        "Inner pipeline diameter (line width, common scale)",
        ha="center",
        fontsize=6.5,
        color=S.INK2,
    )
    fig.suptitle(
        f"Optimised networks, {GROUPS[group]} (Algorithm A+B)",
        fontsize=8.5,
        fontweight="bold",
        y=0.99,
    )
    fig.subplots_adjust(wspace=0.04, bottom=0.1, top=0.86, left=0.01, right=0.99)
    return S.save(fig, fname)


def fig05():
    return _network_maps("clinker", "fig05_clinker_networks")


def fig06():
    return _network_maps("cement_lime", "fig06_cement_lime_networks")


# ------------------------------------------------------------------ figure 7
def fig07():
    rows = []
    for group in GROUPS:
        for key in SINK_ORDER:
            sc = scenario(f"{group}_{key}")
            o = sc["summary"]["optimisation"]
            q = sc["summary"]["scenario"]["total_supply_t_per_year"]
            b = sc["net"][sc["net"]["flow_t_per_year"] > 0]
            rows.append(
                {
                    "group": group,
                    "sink": key,
                    "cost": o["final_cost"],
                    "length": o["built_length_m"],
                    "per_cap": o["final_cost"] / q,
                    "d": b["diameter_m"].to_numpy(),
                    "L": b["length_m"].to_numpy(),
                }
            )
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1, 1, 1, 1.35]})
    x = np.arange(2)
    wbar = 0.27
    for j, key in enumerate(SINK_ORDER):
        name, col = S.SINKS[S.SINK_KEYS[key]]
        sel = [r for r in rows if r["sink"] == key]
        for ax, field, scale in (
            (axs[0], "length", 1e-3),
            (axs[1], "cost", 1e-9),
            (axs[2], "per_cap", 1.0),
        ):
            ax.bar(
                x + (j - 1) * (wbar + 0.02),
                [r[field] * scale for r in sel],
                wbar,
                color=col,
                label=name,
            )
    for ax, lab, t in zip(
        axs[:3],
        ["km", "bn EUR", "EUR per t CO$_2$/yr"],
        ["a  Built length", "b  Investment", "c  Per capacity"],
        strict=True,
    ):
        ax.set_xticks(x, ["36\nclinker", "81 cement\n+ lime"])
        ax.set_ylabel(lab)
        ax.set_title(t, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", lw=0.3, color="#e0e0e0")
        ax.set_axisbelow(True)
    ax = axs[3]
    for r in rows:
        col = S.SINKS[S.SINK_KEYS[r["sink"]]][1]
        o = np.argsort(r["d"])
        cum = np.cumsum(r["L"][o]) / r["L"].sum()
        ax.step(
            np.r_[0, r["d"][o]],
            np.r_[0, cum],
            where="post",
            color=col,
            lw=1.0,
            ls="-" if r["group"] == "cement_lime" else (0, (2.5, 1.2)),
        )
    ax.set_xlim(0, 0.7)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Inner diameter (m)")
    ax.set_ylabel("Share of built length ≤ D")
    ax.set_title("d  Diameter distribution", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(lw=0.3, color="#e0e0e0")
    ax.legend(
        handles=[
            Line2D([], [], color=S.INK2, ls=(0, (2.5, 1.2)), label="36 clinker"),
            Line2D([], [], color=S.INK2, ls="-", label="81 cement + lime"),
        ],
        loc="lower right",
        fontsize=6,
    )
    fig.legend(
        handles=[
            Patch(color=S.SINKS[S.SINK_KEYS[k]][1], label=S.SINKS[S.SINK_KEYS[k]][0])
            for k in SINK_ORDER
        ],
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.04),
        fontsize=7,
    )
    fig.subplots_adjust(wspace=0.55, top=0.82)
    return S.save(fig, "fig07_scenario_comparison")


# ------------------------------------------------------------------ figure 10
def fig10():
    scs = [scenario(f"cement_lime_{s}") for s in SINK_ORDER]
    vals = np.concatenate([sc["marginal"]["marginal_cost_per_t_per_year"].to_numpy() for sc in scs])
    vmax = float(np.nanquantile(vals, 0.98))
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.4))
    cmap = plt.get_cmap("YlOrRd")
    for i, (ax, key, sc) in enumerate(zip(axs, SINK_ORDER, scs, strict=True)):
        S.draw_borders(ax, lw=0.35)
        built = sc["net"][sc["net"]["flow_t_per_year"] > 0]
        S.draw_lines(ax, built, color="#bdbdbd", lw=0.7, zorder=2)
        m = sc["marginal"].merge(sc["terms"][["id", "x", "y"]], left_on="emitter", right_on="id")
        scat = ax.scatter(
            m["x"] / 1e3,
            m["y"] / 1e3,
            c=m["marginal_cost_per_t_per_year"],
            cmap=cmap,
            vmin=0,
            vmax=vmax,
            s=14,
            edgecolor=S.INK,
            lw=0.4,
            zorder=5,
        )
        S.draw_terminals(ax, sc["terms"][sc["terms"]["supply"] <= 0], label_sinks=False)
        ax.set_title(f"{'abc'[i]}  {S.SINKS[S.SINK_KEYS[key]][0]}", loc="left", fontsize=7.5)
        S.map_axes(ax)
    cb = fig.colorbar(scat, ax=axs, orientation="horizontal", shrink=0.5, pad=0.03, extend="max")
    cb.set_label(
        "Stand-alone marginal investment per unit of annual capacity "
        "(EUR per t CO$_2$/yr; not levelised)"
    )
    fig.suptitle(
        "Marginal costs per installation, 81 cement clinker and lime installations "
        "(fixed optimised topology)",
        fontsize=8.5,
        fontweight="bold",
    )
    return S.save(fig, "fig10_marginal_costs")


# ------------------------------------------------------------------ figure 12
def fig12():
    d = GER / "cement_lime_regional"
    s = json.loads((d / "summary.json").read_text())
    em = all_emitters()
    sk = all_sinks()
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 4.6))
    handles = []
    for sid, (name, col) in S.SINKS.items():
        ids = set(s["regions"].get(sid, {}).get("emitters", []))
        e = em[em["id"].isin(ids)]
        axs[0].scatter(
            e["x"] / 1e3,
            e["y"] / 1e3,
            s=6 + e["supply"] * 8e-6,
            color=col,
            edgecolor=S.INK,
            lw=0.4,
            zorder=5,
        )
        axs[1].scatter(
            e["x"] / 1e3, e["y"] / 1e3, s=5, color=col, edgecolor=S.INK, lw=0.3, zorder=5
        )
        reg = s["regions"].get(sid)
        lab = f"{name}: {len(e)} installations, {e['supply'].sum() / 1e6:.1f} Mt/yr" + (
            f"; network {reg['cost'] / 1e9:.2f} bn EUR, {reg['built_length_m'] / 1e3:,.0f} km"
            if reg
            else ""
        )
        handles.append(Line2D([], [], marker="o", ls="-", color=col, mec=S.INK, ms=5, label=lab))
        g = d / sid / "network.gpkg"
        if g.exists():
            net = gpd.read_file(g, layer="optimised_network")
            b = net[net["flow_t_per_year"] > 0]
            S.draw_lines(axs[1], b, widths=S.diameter_width(b["diameter_m"]), color=col)
        srow = sk[sk["id"] == sid].iloc[0]
        for ax in axs:
            ax.scatter(
                [srow["x"] / 1e3],
                [srow["y"] / 1e3],
                marker="*",
                s=170,
                color=col,
                edgecolor=S.INK,
                lw=0.6,
                zorder=6,
            )
    for ax in axs:
        S.draw_borders(ax, lw=0.35)
        S.map_axes(ax)
    axs[0].set_title("a  Euclidean pre-assignment", loc="left")
    axs[1].set_title("b  Routed network per region", loc="left")
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=1,
        bbox_to_anchor=(0.5, -0.01),
        fontsize=6.5,
        title=f"Total {s['total_cost'] / 1e9:.2f} bn EUR (sum of regional networks; "
        "approximation, not a global multi-sink optimum)",
        title_fontsize=6.5,
    )
    fig.subplots_adjust(wspace=0.04, bottom=0.17)
    return S.save(fig, "fig12_regional_clustering")


# ------------------------------------------------------------------ figures 8, 9, 11
SCEN6 = [f"{g}_{k}" for g in ("clinker", "cement_lime") for k in SINK_ORDER]


def _res(name: str) -> pd.DataFrame:
    p = S.RESULTS / name
    if not p.exists():
        raise SystemExit(f"missing {p}")
    return pd.read_csv(p)


def _scen_style(scen: str) -> dict:
    sid = S.SINK_KEYS[
        scen.split("_", 1)[1] if scen.startswith("clinker") else scen.split("_", 2)[2]
    ]
    name, col = S.SINKS[sid]
    clinker = scen.startswith("clinker")
    return {
        "color": col,
        "ls": "-" if clinker else (0, (4, 1.5)),
        "label": f"{'36' if clinker else '81'} installations, {name}",
    }


MS_LABEL = "multi-start A (routed-length, p = 0.3), best so far"


def fig08():
    """Best objective versus computation for multi-start A and single searches."""
    bench = _res("optimisation_benchmarks.csv")
    curves = _res("multistart_curves.csv")
    hyb = _res("hybrid_summary.csv")
    var = _res("multistart_variants.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    marks = {
        "A": ("o", "A from routed-length tree"),
        "AB_r3": ("s", "A+B, radius 3, routed-length tree"),
        "ext": ("D", "A+B, best extended neighbourhood"),
        "hyb": ("^", "multi-start + B (100 starts, top 20)"),
    }
    for scen in SCEN6:
        st = _scen_style(scen)
        b = bench[bench["scenario"] == scen]
        c = curves[curves["scenario"] == scen]
        h = hyb[(hyb["scenario"] == scen) & (hyb["pool_starts"] == 100) & (hyb["top_k"] == 20)]
        best = min(
            b["final_cost"].min(),
            c["final_cost"].min(),
            var.loc[var["scenario"] == scen, "best"].min(),
            h["hybrid_best"].min() if len(h) else np.inf,
        )

        def gap(v, best=best):
            return 100 * (np.asarray(v, dtype=float) / best - 1)

        single = b[b["stage"].astype(str).isin(["1", "2", "3"])].set_index("label")
        ext = single[single.index.str.endswith("_ext")]
        pts = {"A": single.loc["A"], "AB_r3": single.loc["AB_r3"]}
        if len(ext):
            pts["ext"] = ext.loc[ext["final_cost"].idxmin()]
        for ax, xcol in ((axs[0], "time"), (axs[1], "evals")):
            x = c["cumulative_time_s"] if xcol == "time" else c["cumulative_evaluations"]
            ax.plot(
                x,
                gap(c["best_so_far"]),
                color=st["color"],
                ls=st["ls"],
                lw=1.2,
                label=st["label"] if xcol == "time" else None,
            )
            for k, r in pts.items():
                xv = (
                    r["runtime_total_s"]
                    if xcol == "time"
                    else (
                        r["evaluations_a"]
                        + (r["evaluations_b"] if pd.notna(r["evaluations_b"]) else 0)
                    )
                )
                ax.scatter(
                    [xv],
                    [gap(r["final_cost"])],
                    marker=marks[k][0],
                    s=22,
                    facecolor="white",
                    edgecolor=st["color"],
                    lw=1.0,
                    zorder=5,
                )
            if len(h):
                hr = h.iloc[0]
                xv = hr["time_total_s"] if xcol == "time" else hr["evaluations_total"]
                ax.scatter(
                    [xv],
                    [gap(hr["hybrid_best"])],
                    marker="^",
                    s=26,
                    color=st["color"],
                    edgecolor=S.INK,
                    lw=0.4,
                    zorder=6,
                )
    for ax in axs:
        ax.set_xscale("log")
        ax.grid(True, which="major", color="#e6e6e6", lw=0.5)
        ax.set_axisbelow(True)
    axs[0].set_xlabel("Computation time (s, sequential)")
    axs[1].set_xlabel("Objective evaluations")
    axs[0].set_ylabel("Gap to best objective found (%)")
    axs[0].set_title("a  Versus computation time", loc="left")
    axs[1].set_title("b  Versus objective evaluations", loc="left")
    axs[0].set_ylim(bottom=-0.05)
    mh = [
        Line2D([], [], marker=m, ls="", mfc="white", mec=S.INK, ms=5, label=lab)
        for k, (m, lab) in marks.items()
        if k != "hyb"
    ]
    mh.append(
        Line2D([], [], marker="^", ls="", color=S.INK2, mec=S.INK, ms=5, label=marks["hyb"][1])
    )
    lh, ll = axs[0].get_legend_handles_labels()
    fig.legend(
        lh + [Line2D([], [], lw=1.2, color=S.INK2, label=MS_LABEL)] + mh,
        ll + [MS_LABEL] + [m.get_label() for m in mh],
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.subplots_adjust(bottom=0.36, wspace=0.08)
    return S.save(fig, "fig08_convergence")


def fig09():
    """Algorithm B on synthetic graphs and on the German candidate networks."""
    syn = _res("synthetic_b_scaling.csv")
    syn = syn[syn["stage"] == "stage1"]
    bench = _res("optimisation_benchmarks.csv")
    fams = ["chain", "raster", "delaunay", "clustered"]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    r3 = bench[bench["label"] == "AB_r3"]
    for i, f in enumerate(fams):
        d = syn[syn["family"] == f]
        kw = dict(s=10, color=S.SERIES[i], alpha=0.75, lw=0, label=f"synthetic: {f}")
        axs[0].scatter(d["m"], d["runtime_B"], **kw)
        axs[1].scatter(d["m"], d["b_improvement_pct"], **kw)
    for grp, mk in (("clinker", "o"), ("cement_lime", "^")):
        g = r3[r3["scenario"].str.startswith(grp)]
        lab = f"German, {'36' if grp == 'clinker' else '81'} installations (routed-length tree)"
        axs[0].scatter(
            g["candidate_edges"],
            g["runtime_b_s"],
            marker=mk,
            s=30,
            facecolor="white",
            edgecolor=S.INK,
            lw=0.9,
            zorder=5,
            label=lab,
        )
        axs[1].scatter(
            g["candidate_edges"],
            g["b_gain_pct"],
            marker=mk,
            s=30,
            facecolor="white",
            edgecolor=S.INK,
            lw=0.9,
            zorder=5,
        )
    from matplotlib.ticker import LogLocator, NullFormatter

    for a_ in axs[:2]:
        a_.set_xscale("log")
        a_.set_xlim(15, 1500)
        a_.xaxis.set_minor_formatter(NullFormatter())
        a_.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
    axs[0].set_yscale("log")
    axs[0].set_xlabel("Candidate edges")
    axs[1].set_xlabel("Candidate edges")
    axs[0].set_ylabel("Algorithm B time (s)")
    axs[1].set_ylabel("Improvement of B over A (%)")
    axs[0].set_title("a  B runtime, radius 3", loc="left")
    axs[1].set_title("b  B improvement, radius 3", loc="left")
    labels = [
        "AB_r2",
        "AB_r3",
        "AB_r4",
        "AB_r5",
        "AB_grow3_max6",
        "AB_r5_ext",
        "AB_r6_ext",
        "AB_grow3_max6_ext",
    ]
    names = ["2", "3", "4", "5", "3→6", "5", "6", "3→6"]
    ax = axs[2]
    for scen in SCEN6:
        st = _scen_style(scen)
        b = bench[bench["scenario"] == scen].set_index("label")
        xs, ys, trunc = [], [], []
        for j, lab in enumerate(labels):
            if lab in b.index:
                xs.append(j)
                ys.append(b.loc[lab, "gain_vs_A_pct"])
                trunc.append(not bool(b.loc[lab, "search_converged"]))
        xs, ys, trunc = map(np.asarray, (xs, ys, trunc))
        off = (SCEN6.index(scen) - 2.5) * 0.08
        ax.plot(xs + off, ys, color=st["color"], ls=st["ls"], lw=0.8)
        ax.scatter(xs[~trunc] + off, ys[~trunc], color=st["color"], s=12, zorder=4, lw=0)
        ax.scatter(
            xs[trunc] + off,
            ys[trunc],
            facecolor="white",
            edgecolor=st["color"],
            s=14,
            zorder=4,
            lw=0.9,
        )
    ax.set_xticks(range(len(labels)), names)
    ax.axvline(4.5, color=S.INK2, lw=0.6, ls=":")
    ax.set_xlabel("B radius:  default budget  |  extended")
    ax.set_ylabel("Improvement over A (%)")
    ax.set_title("c  German, routed-length tree", loc="left")
    for a_ in axs:
        a_.grid(True, color="#e6e6e6", lw=0.5)
        a_.set_axisbelow(True)
    h0, l0 = axs[0].get_legend_handles_labels()
    sh = [
        Line2D(
            [],
            [],
            color=_scen_style(s_)["color"],
            ls=_scen_style(s_)["ls"],
            lw=1,
            label=_scen_style(s_)["label"],
        )
        for s_ in SCEN6
    ]
    sh.append(
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            mfc="white",
            mec=S.INK2,
            ms=4,
            label="limit reached (not converged)",
        )
    )
    fig.legend(
        h0 + sh,
        l0 + [x.get_label() for x in sh],
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, -0.03),
    )
    fig.subplots_adjust(bottom=0.42, wspace=0.42)
    return S.save(fig, "fig09_b_scaling")


def fig11():
    """One-at-a-time geographical sensitivity of the optimised networks."""
    g = _res("geographical_sensitivity.csv")
    order = [
        ("cdda_simplified_100m", "Protected areas simplified 100 m"),
        ("cdda_simplified_300m", "Protected areas simplified 300 m"),
        ("cdda_simplified_1000m", "Protected areas simplified 1000 m"),
        ("protected_x5", "Protected-area multiplier 5 (10)"),
        ("protected_x20", "Protected-area multiplier 20 (10)"),
        ("pipelines_x0.5", "Pipeline-corridor multiplier 0.5 (0.25)"),
        ("pipelines_x1", "Pipeline-corridor multiplier 1 (0.25)"),
        ("pipelines_diameter_gt350", "Pipelines DN > 350 (DN ≥ 350)"),
        ("pipelines_diameter_ge600", "Pipelines DN ≥ 600"),
        ("pipelines_all_diameters", "Pipelines, all diameters"),
        ("slope_fixed_angle", "Slope: fixed-angle classes"),
        ("slope_relative_dn_0_250", "Slope: relative DN 0–250"),
        ("k7", "Neighbours k = 7 (14)"),
        ("k10", "Neighbours k = 10"),
        ("k20", "Neighbours k = 20"),
        ("pruning_off", "Cycle pruning off"),
        ("pruning_area_100km2", "Pruning area limit 100 km² (50)"),
        ("pruning_cycles_3_8", "Pruned cycles of 3–8 nodes (3–6)"),
        ("ties_seed1", "Tie resolution, seed 1"),
        ("ties_seed2", "Tie resolution, seed 2"),
        ("ties_seed3", "Tie resolution, seed 3"),
    ]
    order = [(v, lab) for v, lab in order if v in set(g["variant"])]
    y = np.arange(len(order))[::-1]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 4.6), sharey=True)
    cols = [
        ("cost_rel_change_pct", "a  Cost change (%)"),
        ("length_rel_change_pct", "b  Length change (%)"),
        ("built_cell_jaccard", "c  Route overlap"),
    ]
    scen = [
        ("clinker_dornum", "o", "36 installations"),
        ("cement_lime_dornum", "^", "81 installations"),
    ]
    ties = g[g["group"] == "tie_resolution"]
    for ax, (col, title) in zip(axs, cols, strict=True):
        if len(ties):
            lo, hi = ties[col].min(), ties[col].max()
            if col != "built_cell_jaccard":
                lo, hi = min(lo, 0), max(hi, 0)
            ax.axvspan(lo, hi, color="#ebebeb", zorder=0, lw=0)
        ax.axvline(1.0 if col == "built_cell_jaccard" else 0.0, color=S.INK2, lw=0.6)
        for sname, mk, lab in scen:
            d = g[g["scenario"] == sname].set_index("variant")
            vals = [d.loc[v, col] if v in d.index else np.nan for v, _ in order]
            ax.scatter(
                vals,
                y + (0.15 if mk == "o" else -0.15),
                marker=mk,
                s=18,
                facecolor="white" if mk == "o" else S.INK2,
                edgecolor=S.INK,
                lw=0.7,
                zorder=4,
                label=lab,
            )
        ax.set_title(title, loc="left")
        ax.grid(True, axis="x", color="#e6e6e6", lw=0.5)
        ax.set_axisbelow(True)
        for b in np.where(np.diff([_grp(v) for v, _ in order]) != 0)[0]:
            ax.axhline(y[b] - 0.5, color="#d0d0d0", lw=0.5)
    axs[2].set_xlim(0, 1.05)
    axs[0].set_yticks(y, [lab for _, lab in order])
    axs[0].set_ylim(-0.7, len(order) - 0.3)
    h, labs = axs[0].get_legend_handles_labels()
    h.append(Patch(color="#ebebeb", label="range of tie-resolution variants"))
    fig.legend(
        h,
        labs + ["range of tie-resolution variants"],
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.55, -0.01),
    )
    fig.text(
        0.01,
        -0.07,
        "Destination Dornum; defaults in parentheses. Every variant is routed and optimised "
        "with A+B (radius 3, routed-length initial tree).\nRoute overlap: Jaccard index "
        "of the raster cells of the built networks.",
        fontsize=7,
        color=S.INK2,
    )
    fig.subplots_adjust(bottom=0.12, wspace=0.08)
    return S.save(fig, "fig11_geographical_sensitivity")


def _grp(v: str) -> int:
    for i, p in enumerate(
        ("cdda", "protected", "pipelines_x", "pipelines_d", "slope", "k", "pruning", "ties")
    ):
        if v.startswith(p) or (p == "pipelines_d" and v == "pipelines_all_diameters"):
            return i
    return 99


FIGURES = {f"fig{i:02d}": globals().get(f"fig{i:02d}") for i in range(1, 13)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args(argv)
    for name, fn in FIGURES.items():
        if fn is None or (a.only and name not in a.only):
            continue
        for p in fn():
            print(p.relative_to(S.ROOT))


if __name__ == "__main__":
    main()
