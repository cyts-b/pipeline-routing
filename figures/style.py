"""Common style and drawing helpers of the documentation figures.

Typography: 8 pt sans-serif text, thin axes. Colours: one fixed categorical order
(blue, orange, aqua, yellow, magenta) in which the three destinations always take the first
three slots; sequential single-hue maps for magnitudes; grey base maps under networks.
Maps are drawn in the routing CRS (EPSG:31468) with coordinates in km.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "case_studies" / "germany"
DATA = CASE / "data"
RESULTS = CASE / "results"
FIGDIR = ROOT / "docs" / "figures"

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK = "#191919"
INK2 = "#666666"
NETWORK = "#b2182b"
SINKS = {
    "803013": ("Dornum", SERIES[0]),
    "400003": ("Zevenaar/Elten", SERIES[1]),
    "813115": ("Lubmin", SERIES[2]),
}
SINK_KEYS = {"dornum": "803013", "zevenaar_elten": "400003", "lubmin": "813115"}
GRID_EXTENT_KM = (4069.8, 4713.0, 5238.0, 6109.8)
CURRENCY = "EUR (2010 coefficients × 1.36)"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8,
        "axes.linewidth": 0.6,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def save(fig, name: str, formats=("png", "pdf")) -> list[Path]:
    """Write ``docs/figures/<name>.<fmt>`` (PNG at 300 dpi and vector PDF)."""
    FIGDIR.mkdir(parents=True, exist_ok=True)
    out = []
    for fmt in formats:
        p = FIGDIR / f"{name}.{fmt}"
        # no creation date in the PDF, so that unchanged figures are byte-identical
        meta = {"CreationDate": None} if fmt == "pdf" else None
        fig.savefig(p, bbox_inches="tight", pad_inches=0.03, metadata=meta)
        out.append(p)
    plt.close(fig)
    return out


def panel_label(ax, text: str) -> None:
    ax.text(
        0.0,
        1.01,
        text,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color=INK,
    )


def map_axes(ax, extent=GRID_EXTENT_KM, ticks: bool = False, scalebar: bool = True) -> None:
    """Equal-aspect map axes in km (EPSG:31468); optional coordinate ticks and scale bar."""
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    if ticks:
        ax.set_xlabel("Easting (km, EPSG:31468)")
        ax.set_ylabel("Northing (km)")
    else:
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.4)
    if scalebar:
        scale_bar(ax)


def scale_bar(ax) -> None:
    """Scale bar in the lower-left corner of a km map."""
    x0e, x1e = ax.get_xlim()
    y0e, y1e = ax.get_ylim()
    w, h = x1e - x0e, y1e - y0e
    length = 100 if w > 300 else (50 if w > 120 else 20)
    x0, y0 = x0e + 0.05 * w, y0e + 0.04 * h
    ax.plot([x0, x0 + length], [y0, y0], color=INK, lw=1.2, solid_capstyle="butt", zorder=8)
    ax.text(
        x0 + length / 2,
        y0 + 0.012 * h,
        f"{length} km",
        ha="center",
        va="bottom",
        fontsize=6.5,
        color=INK,
        zorder=8,
    )


def raster_extent_km(raster) -> tuple[float, float, float, float]:
    xmin, ymin, xmax, ymax = raster.bounds()
    return xmin / 1e3, xmax / 1e3, ymin / 1e3, ymax / 1e3


def north_up(values: np.ndarray, raster) -> np.ndarray:
    v = values
    if raster.transform.e > 0:
        v = v[::-1, :]
    if raster.transform.a < 0:
        v = v[:, ::-1]
    return v


_COUNTRIES = None


def countries():
    """Natural Earth country polygons in the routing CRS (cached)."""
    global _COUNTRIES
    if _COUNTRIES is None:
        import geopandas as gpd

        _COUNTRIES = gpd.read_file(DATA / "layers.gpkg", layer="ne_countries").to_crs("EPSG:31468")
    return _COUNTRIES


def draw_borders(ax, lw: float = 0.5, color: str = "#8c8c8c") -> None:
    c = countries()
    for geom in c.boundary.geometry:
        for line in getattr(geom, "geoms", [geom]):
            x, y = line.xy
            ax.plot(np.asarray(x) / 1e3, np.asarray(y) / 1e3, color=color, lw=lw, zorder=2)


def draw_lines(ax, gdf, widths=None, color=NETWORK, lw: float = 0.6, zorder: int = 3, **kw):
    """Draw LineString geometries (metres) in km with per-feature widths."""
    ws = np.full(len(gdf), lw) if widths is None else np.asarray(widths, dtype=float)
    for geom, w in zip(gdf.geometry, ws, strict=True):
        for line in getattr(geom, "geoms", [geom]):
            x, y = line.xy
            ax.plot(
                np.asarray(x) / 1e3,
                np.asarray(y) / 1e3,
                color=color,
                lw=w,
                solid_capstyle="round",
                solid_joinstyle="round",
                zorder=zorder,
                **kw,
            )


D_MAX_M = 0.7  # diameter of the widest line in every German network map


def diameter_width(d_m, d_max: float = D_MAX_M) -> np.ndarray:
    """Line width (pt) proportional to inner diameter; one scale for all network maps."""
    return 0.35 + 3.0 * np.asarray(d_m, dtype=float) / d_max


def diameter_legend(ax, values=(0.1, 0.3, 0.6), loc="lower right", title="Inner diameter") -> None:
    from matplotlib.lines import Line2D

    h = [Line2D([], [], color=NETWORK, lw=float(diameter_width(v))) for v in values]
    ax.legend(
        h,
        [f"{v:g} m" for v in values],
        loc=loc,
        title=title,
        title_fontsize=7,
        handlelength=2.2,
        borderaxespad=0.3,
    )


def draw_terminals(
    ax,
    terminals,
    sink_id: str | None = None,
    size_scale: float = 1.2e-5,
    lime_marker: str = "^",
    label_sinks: bool = True,
) -> None:
    """Emitters (size ~ emissions; circles clinker, triangles lime) and destination(s)."""
    t = terminals
    em = t[t["supply"] > 0]
    if "activity" in em.columns:
        lime = em["activity"].astype(str).str.lower().str.contains("lime").to_numpy()
    else:
        lime = np.zeros(len(em), dtype=bool)
    for sel, marker in ((~lime, "o"), (lime, lime_marker)):
        e = em[sel]
        if len(e) == 0:
            continue
        ax.scatter(
            e["x"] / 1e3,
            e["y"] / 1e3,
            s=6 + e["supply"] * size_scale,
            marker=marker,
            facecolor="white",
            edgecolor=INK,
            linewidth=0.6,
            zorder=5,
        )
    sinks = t[t["supply"] <= 0] if sink_id is None else t[t["id"].astype(str) == str(sink_id)]
    for _, s in sinks.iterrows():
        name, col = SINKS.get(str(s["id"]), (str(s["id"]), SERIES[0]))
        ax.scatter(
            [s["x"] / 1e3],
            [s["y"] / 1e3],
            marker="*",
            s=150,
            color=col,
            edgecolor=INK,
            linewidth=0.6,
            zorder=6,
        )
        if label_sinks:
            ax.annotate(
                name,
                (s["x"] / 1e3, s["y"] / 1e3),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=7,
                color=INK,
                zorder=7,
            )


def terminal_legend(ax, loc="upper left", lime: bool = False, extra=()):
    from matplotlib.lines import Line2D

    h = [
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            mfc="white",
            mec=INK,
            ms=5,
            label="Cement clinker installation" if lime else "Emitter (size ∝ emissions)",
        )
    ]
    if lime:
        h.append(
            Line2D([], [], marker="^", ls="", mfc="white", mec=INK, ms=5, label="Lime installation")
        )
    h.append(
        Line2D(
            [],
            [],
            marker="*",
            ls="",
            color=SERIES[0],
            mec=INK,
            ms=9,
            label="Hypothetical destination",
        )
    )
    h.extend(extra)
    ax.legend(
        handles=h, loc=loc, borderaxespad=0.3, frameon=True, framealpha=0.85, edgecolor="none"
    )
