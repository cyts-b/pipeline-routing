"""Tabulate and plot the German sink scenarios after they have been run.

Usage (from the repository root, after ``pipeline-routing run`` for each scenario)::

    uv run python case_studies/germany/compare_scenarios.py outputs/germany

Reads ``<out>/<scenario>/summary.json`` and ``optimised_edges.csv`` and writes
``scenario_comparison.csv``, ``scenario_comparison.json`` and two figures into ``<out>``.
The sinks are hypothetical demonstration endpoints; costs are investment costs of the
pipeline network only (no capture, injection or storage costs).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from pipeline_routing.plotting import plot_scenario_costs, save  # noqa: E402

SCENARIOS = {
    "dornum": "Dornum",
    "zevenaar_elten": "Zevenaar/Elten",
    "lubmin": "Lubmin",
}
REFERENCE = {"reference_raster_dornum": "Dornum (reference raster)"}


def collect(out: Path, names: dict[str, str]) -> pd.DataFrame:
    """One row per scenario with costs, lengths, search statistics and resources."""
    rows = []
    for key, label in names.items():
        p = out / key / "summary.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text())
        o, c = s["optimisation"], s["candidate"]
        sink = s["scenario"].get("sink")
        snap = {t["id"]: t for t in c["terminal_snapping"]}
        rows.append(
            {
                "scenario": key,
                "label": label,
                "n_emitters": s["scenario"]["n_emitters"],
                "supply_t_per_year": s["scenario"]["total_supply_t_per_year"],
                "candidate_nodes": c["candidate_nodes"],
                "candidate_edges": c["candidate_edges"],
                "candidate_length_km": c["candidate_length_m"] / 1000,
                "initial_cost": o["initial_cost"],
                "cost_after_a": o["cost_after_a"],
                "final_cost": o["final_cost"],
                "a_gain_pct": 100 * (o["initial_cost"] - o["cost_after_a"]) / o["initial_cost"],
                "b_gain_pct": 100 * (o["cost_after_a"] - o["final_cost"]) / o["initial_cost"],
                "a_moves": o["a_moves"],
                "b_moves": o["b_moves"],
                "evaluations_a": o["evaluations_a"],
                "evaluations_b": o["evaluations_b"],
                "stop_reason_a": o["stop_reason_a"],
                "stop_reason_b": o["stop_reason_b"],
                "built_length_km": o["built_length_m"] / 1000,
                "cost_per_t_per_year": o["final_cost"] / s["scenario"]["total_supply_t_per_year"],
                "sink_snap_distance_m": snap.get(sink, {}).get("distance_m"),
                "relocated_terminals": len(c["relocated_terminals"]),
                "omitted_connection_length_m": c["omitted_connection_length_m"],
                "candidate_network_s": s["timings"]["candidate_network_s"],
                "optimisation_s": s["timings"]["optimisation_s"],
                "peak_memory_mb": s["peak_memory_mb"],
            }
        )
    return pd.DataFrame(rows)


def network_panels(out: Path, names: dict[str, str], path: Path) -> None:
    """Optimised networks side by side, line width by diameter."""
    keys = [k for k in names if (out / k / "network.gpkg").exists()]
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 5.4), squeeze=False)
    for ax, key in zip(axes[0], keys, strict=True):
        gpkg = out / key / "network.gpkg"
        cand = gpd.read_file(gpkg, layer="candidate_edges")
        net = gpd.read_file(gpkg, layer="optimised_network")
        term = gpd.read_file(gpkg, layer="terminals")
        cand.plot(ax=ax, color="0.8", lw=0.4)
        built = net[net["flow_t_per_year"] > 0]
        built.plot(
            ax=ax, color="tab:red", lw=0.6 + 4 * built["diameter_m"] / net["diameter_m"].max()
        )
        em = term[term["supply"] > 0]
        em.plot(
            ax=ax, color="tab:blue", markersize=6 + em["supply"] * 1.5e-5, edgecolor="k", lw=0.3
        )
        term[term["supply"] == 0].plot(
            ax=ax, marker="*", color="gold", markersize=180, edgecolor="k"
        )
        s = json.loads((out / key / "summary.json").read_text())["optimisation"]
        ax.set_title(
            f"{names[key]}\n{s['final_cost'] / 1e9:.2f} bn, {s['built_length_m'] / 1e3:,.0f} km"
        )
        ax.set_axis_off()
        ax.set_aspect("equal")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path, help="directory holding the scenario output folders")
    a = ap.parse_args(argv)
    df = collect(a.out, SCENARIOS | REFERENCE)
    if df.empty:
        raise SystemExit("no scenario summaries found")
    df.to_csv(a.out / "scenario_comparison.csv", index=False)
    (a.out / "scenario_comparison.json").write_text(df.to_json(orient="records", indent=1))
    main_df = df[df["scenario"].isin(list(SCENARIOS))]
    ax = plot_scenario_costs(
        list(main_df["label"]), list(main_df["final_cost"]), list(main_df["built_length_km"] * 1e3)
    )
    ax.set_title("Optimised network cost per hypothetical sink\n(36 clinker installations)")
    save(ax, a.out / "fig_scenario_costs.png")
    network_panels(a.out, SCENARIOS, a.out / "fig_scenario_networks.png")
    with pd.option_context("display.width", 200, "display.max_columns", 40):
        print(df.drop(columns=["label"]).T.to_string())


if __name__ == "__main__":
    main()
