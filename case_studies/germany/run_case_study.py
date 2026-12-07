"""Run all German demonstration scenarios.

Usage (from the repository root)::

    uv run python case_studies/germany/run_case_study.py [--out outputs/germany] [--force]

Each scenario is written to ``<out>/<scenario>/``; scenarios with an existing
``summary.json`` are skipped unless ``--force`` is given. About 3–4 minutes in total on a
laptop (peak memory below 1 GB). The destinations are hypothetical transport end points;
no CO2 export, injection or storage capacity is implied.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from pipeline_routing.workflow import RegionalResult, run_scenario

CASE = Path(__file__).resolve().parent
SCENARIOS = [
    "clinker_dornum",
    "clinker_zevenaar_elten",
    "clinker_lubmin",
    "cement_lime_dornum",
    "cement_lime_zevenaar_elten",
    "cement_lime_lubmin",
    "cement_lime_regional",
    "reference_raster_clinker_dornum",
]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("outputs/germany"))
    ap.add_argument("--force", action="store_true", help="rerun completed scenarios")
    ap.add_argument("--scenarios", nargs="*", default=SCENARIOS)
    a = ap.parse_args(argv)
    for name in a.scenarios:
        out = a.out / name
        if (out / "summary.json").exists() and not a.force:
            print(f"{name}: exists, skipped")
            continue
        t0 = time.perf_counter()
        res = run_scenario(CASE / f"{name}.toml", out)
        dt = time.perf_counter() - t0
        if isinstance(res, RegionalResult):
            print(f"{name}: total cost {res.total_cost / 1e9:.3f} bn, {dt:.0f} s")
        else:
            r = res.optimisation
            print(
                f"{name}: cost {r.final_cost / 1e9:.3f} bn, "
                f"{r.evaluation.built_length / 1e3:,.0f} km, A {r.stop_reason_a}, "
                f"B {r.stop_reason_b}, {dt:.0f} s"
            )


if __name__ == "__main__":
    main()
