"""Tabulate the German scenarios after they have been run.

Usage (from the repository root, after ``run_case_study.py``)::

    uv run python case_studies/germany/compare_scenarios.py [--out outputs/germany]

Reads ``<out>/<scenario>/summary.json`` and ``optimised_edges.csv`` of every single-
destination scenario and writes ``<out>/scenario_comparison.csv``: candidate-graph size,
built length, investment, investment per unit of transported CO2, length-weighted diameter
statistics, the objective after each search stage, runtime and peak memory. Costs are
pipeline investment costs only (no capture, compression, injection or storage); the
destinations are hypothetical transport end points.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SCENARIOS = [
    "clinker_dornum",
    "clinker_zevenaar_elten",
    "clinker_lubmin",
    "cement_lime_dornum",
    "cement_lime_zevenaar_elten",
    "cement_lime_lubmin",
    "reference_raster_clinker_dornum",
]


def weighted_quantile(x: np.ndarray, w: np.ndarray, q: float) -> float:
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, q * c[-1])])


def row(out: Path, name: str) -> dict | None:
    d = out / name
    if not (d / "summary.json").exists():
        return None
    s = json.loads((d / "summary.json").read_text())
    e = pd.read_csv(d / "optimised_edges.csv")
    b = e[e["flow_t_per_year"] > 0]
    opt, cand = s["optimisation"], s["candidate"]
    supply = s["scenario"]["total_supply_t_per_year"]
    L, D = b["length_m"].to_numpy(), b["diameter_m"].to_numpy()
    return {
        "scenario": name,
        "destination": s["scenario"]["sink"],
        "installations": s["scenario"]["n_emitters"],
        # installations at identical coordinates share one terminal and supply node
        "supply_nodes": cand["n_terminal_nodes"] - 1,
        "supply_mt_per_year": supply / 1e6,
        "candidate_nodes": cand["candidate_nodes"],
        "candidate_edges": cand["candidate_edges"],
        "built_length_km": L.sum() / 1e3,
        "investment_bn": opt["final_cost"] / 1e9,
        "investment_per_capacity_eur_per_t_yr": opt["final_cost"] / supply,
        "diameter_median_m_length_weighted": weighted_quantile(D, L, 0.5),
        "diameter_max_m": float(D.max()),
        "length_share_diameter_ge_0_5_m_pct": 100 * L[D >= 0.5].sum() / L.sum(),
        "initial_cost_bn": opt["initial_cost"] / 1e9,
        "cost_after_a_bn": opt["cost_after_a"] / 1e9,
        "b_gain_pct": 100 * (1 - opt["final_cost"] / opt["cost_after_a"]),
        "b_moves": opt["b_moves"],
        "search_converged": opt["search_converged"],
        "runtime_s": sum(s["timings"].values()),
        "peak_memory_mb": s["peak_memory_mb"],
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("outputs/germany"))
    a = ap.parse_args(argv)
    rows = [r for n in SCENARIOS if (r := row(a.out, n)) is not None]
    if not rows:
        raise SystemExit(f"no scenario outputs in {a.out}; run run_case_study.py first")
    t = pd.DataFrame(rows)
    t.to_csv(a.out / "scenario_comparison.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 12):
        print(
            t[
                [
                    "scenario",
                    "installations",
                    "supply_nodes",
                    "candidate_edges",
                    "built_length_km",
                    "investment_bn",
                    "investment_per_capacity_eur_per_t_yr",
                    "b_gain_pct",
                    "runtime_s",
                ]
            ]
            .round(3)
            .to_string(index=False)
        )
    print(f"written {a.out / 'scenario_comparison.csv'}")


if __name__ == "__main__":
    main()
