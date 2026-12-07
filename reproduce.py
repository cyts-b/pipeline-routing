"""Regenerate all standard results and documentation figures from the repository alone.

Usage (from the repository root)::

    uv run python reproduce.py                  # everything, ~5 min, < 1 GB memory
    uv run python reproduce.py --skip-existing  # reuse scenario outputs already in outputs/

Steps (each reuses an existing script or CLI command):

1. synthetic example                 pipeline-routing example --out outputs/example
2. German cost surface               pipeline-routing surface case_studies/germany/surface.toml
3. German candidate graphs and the   case_studies/germany/run_case_study.py
   eight standard scenarios
4. scenario comparison table         case_studies/germany/compare_scenarios.py
5. user-defined cost model example   pipeline-routing optimise examples/custom_cost_model/...
6. all documentation figures         figures/make_figures.py  (writes docs/figures/)
7. check                             key numbers against case_studies/reference_results.csv
                                     and the current-default rows of
                                     case_studies/germany/results/default_validation.csv

Outputs go to ``outputs/`` (ignored by Git). The expensive optimisation and sensitivity
benchmarks are not rerun: figures 8, 9 and 11 are drawn from the packaged tables in
``case_studies/germany/results/`` (see docs/figure_gallery.md). Every scenario search
converges within its budget, so costs and networks are deterministic; only run times differ
between machines.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
GER = OUT / "germany"
REFERENCE = ROOT / "case_studies" / "reference_results.csv"
VALIDATION = ROOT / "case_studies" / "germany" / "results" / "default_validation.csv"
RTOL = 1e-9  # converged searches are deterministic; allow for floating-point summation only


def cli() -> list[str]:
    exe = shutil.which("pipeline-routing", path=str(Path(sys.executable).parent))
    if exe is None:
        raise SystemExit("pipeline-routing is not installed in this environment; run `uv sync`")
    return [exe]


def step(name: str, cmd: list[str], log: list[dict]) -> None:
    print(f"\n=== {name}\n$ {' '.join(str(c) for c in cmd)}", flush=True)
    t0 = time.perf_counter()
    subprocess.run([str(c) for c in cmd], cwd=ROOT, check=True)
    log.append({"step": name, "seconds": time.perf_counter() - t0})


def collect() -> list[dict]:
    """Key numbers of every standard run (costs in EUR, lengths in m)."""
    rows = []

    def add(run, sub, cost, length=None, edges=None):
        rows.append(
            {"run": run, "variant": sub, "cost": cost, "built_length_m": length, "edges": edges}
        )

    s = json.loads((OUT / "example" / "summary.json").read_text())
    for k in ("a", "a+b", "multistart"):
        add("synthetic_example", k, s[k]["final_cost"], s[k]["built_length_m"])
    for sid, reg in sorted(s["multi_sink"]["regions"].items()):
        if reg["emitters"]:
            add("synthetic_example", f"multi_sink_{sid}", reg["cost"], reg["built_length_m"])
    for d in sorted(p for p in GER.iterdir() if (p / "summary.json").exists()):
        s = json.loads((d / "summary.json").read_text())
        if "regions" in s:
            for sid, reg in sorted(s["regions"].items()):
                add(d.name, f"region_{sid}", reg["cost"], reg["built_length_m"])
            add(d.name, "total", s["total_cost"])
        else:
            o = s["optimisation"]
            add(
                d.name,
                "a+b",
                o["final_cost"],
                o["built_length_m"],
                s["candidate"]["candidate_edges"],
            )
    s = json.loads((OUT / "custom_cost_model" / "summary.json").read_text())
    add(
        "custom_cost_model",
        "terrain_power_law",
        s["optimisation"]["final_cost"],
        s["optimisation"]["built_length_m"],
    )
    return rows


def check(rows: list[dict], update: bool) -> bool:
    import numpy as np
    import pandas as pd

    new = pd.DataFrame(rows)
    new.to_csv(OUT / "reference_results.csv", index=False)
    if update:
        new.to_csv(REFERENCE, index=False)
        print(f"updated {REFERENCE.relative_to(ROOT)}")
    ok = True
    ref = pd.read_csv(REFERENCE)
    m = ref.merge(new, on=["run", "variant"], how="outer", suffixes=("_ref", ""), indicator=True)
    missing = m[m["_merge"] != "both"]
    if len(missing):
        ok = False
        print("runs missing on one side:\n", missing[["run", "variant", "_merge"]])
    both = m[m["_merge"] == "both"]
    for col in ("cost", "built_length_m", "edges"):
        a, b = both[f"{col}_ref"].to_numpy(float), both[col].to_numpy(float)
        bad = ~(np.isclose(a, b, rtol=RTOL, atol=0) | (np.isnan(a) & np.isnan(b)))
        if bad.any():
            ok = False
            print(f"{col} differs:\n", both.loc[bad, ["run", "variant", f"{col}_ref", col]])
    print(
        f"{len(both)} results compared with {REFERENCE.relative_to(ROOT)}: "
        f"{'identical' if ok else 'DIFFERENCES'} (rtol {RTOL:g})"
    )
    # current defaults in the packaged benchmark table (euclidean tree, A+B r3)
    v = pd.read_csv(VALIDATION)
    v = v[v["configuration"] == "new_ab"]
    nn = new.set_index(["run", "variant"])["cost"]
    agree = [
        bool(np.isclose(nn[(r.scenario, "a+b")], r.final_cost, rtol=RTOL))
        for r in v.itertuples()
        if (r.scenario, "a+b") in nn.index
    ]
    ok &= all(agree)
    print(
        f"{sum(agree)}/{len(agree)} A+B costs equal the current-default rows of "
        f"{VALIDATION.relative_to(ROOT)}"
    )
    return ok


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--skip-existing",
        action="store_true",
        help="keep German scenario outputs that already exist in outputs/germany",
    )
    ap.add_argument(
        "--update-reference",
        action="store_true",
        help="overwrite case_studies/reference_results.csv with this run",
    )
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    log: list[dict] = []
    py = sys.executable
    step("1 synthetic example", cli() + ["example", "--out", OUT / "example"], log)
    step(
        "2 German cost surface",
        cli() + ["surface", "case_studies/germany/surface.toml", "--out", GER / "cost_surface.tif"],
        log,
    )
    step(
        "3 German scenarios (candidate graphs and optimisation)",
        [py, "case_studies/germany/run_case_study.py", "--out", GER]
        + ([] if a.skip_existing else ["--force"]),
        log,
    )
    step(
        "4 scenario comparison",
        [py, "case_studies/germany/compare_scenarios.py", "--out", GER],
        log,
    )
    step(
        "5 user-defined cost model example",
        cli()
        + [
            "optimise",
            "examples/custom_cost_model/graph.json",
            "--config",
            "examples/custom_cost_model/model.toml",
            "--out",
            OUT / "custom_cost_model",
        ],
        log,
    )
    step("6 documentation figures", [py, "figures/make_figures.py"], log)
    print("\n=== 7 check")
    ok = check(collect(), a.update_reference)
    total = time.perf_counter() - t0
    print(
        "\nstep times (s): " + ", ".join(f"{r['step'].split()[0]}: {r['seconds']:.0f}" for r in log)
    )
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
        print(f"total {total:.0f} s; peak memory of any step {peak:.0f} MB")
    except ImportError:  # not available on Windows
        print(f"total {total:.0f} s")
    if not ok:
        raise SystemExit("reproduction check failed")


if __name__ == "__main__":
    main()
