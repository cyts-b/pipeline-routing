"""Command-line interface: ``pipeline-routing <command> ...``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__


def _budget_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("optimisation overrides (default: configuration file values)")
    g.add_argument("--method", choices=["a", "a+b", "multistart"])
    g.add_argument("--a-time-limit", type=float)
    g.add_argument("--a-max-evaluations", type=int)
    g.add_argument("--b-time-limit", type=float)
    g.add_argument("--b-max-evaluations", type=int)
    g.add_argument("--b-max-trees-per-path", type=int)
    g.add_argument("--multistart-starts", type=int)
    g.add_argument("--multistart-seed", type=int)
    g.add_argument("--multistart-time-limit", type=float)
    g.add_argument(
        "--no-limits", action="store_true", help="disable all time and evaluation limits"
    )


def _apply_overrides(cfg, a) -> None:
    o = cfg.optimisation
    for k in (
        "method",
        "a_time_limit",
        "a_max_evaluations",
        "b_time_limit",
        "b_max_evaluations",
        "b_max_trees_per_path",
        "multistart_starts",
        "multistart_seed",
        "multistart_time_limit",
    ):
        v = getattr(a, k, None)
        if v is not None:
            setattr(o, k, v)
    if getattr(a, "no_limits", False):
        for k in (
            "a_time_limit",
            "a_max_evaluations",
            "b_time_limit",
            "b_max_evaluations",
            "b_max_trees_per_path",
            "multistart_time_limit",
            "multistart_max_evaluations",
        ):
            setattr(o, k, None)
    o.validate()


def _print_summary(res) -> None:
    s = res.summary()
    keys = (
        "initial_cost",
        "cost_after_a",
        "final_cost",
        "a_moves",
        "b_moves",
        "evaluations_a",
        "evaluations_b",
        "stop_reason_a",
        "stop_reason_b",
        "stop_reason_multistart",
        "search_converged",
        "built_length_m",
        "runtime_total_s",
    )
    print(json.dumps({k: s[k] for k in keys}, indent=1))


def cmd_example(a) -> None:
    from .synthetic import run_synthetic_example

    s = run_synthetic_example(a.out, figures=not a.no_figures)
    for m in ("a", "a+b", "multistart"):
        print(
            f"{m:>10}: cost {s[m]['final_cost']:,.0f}  (initial {s[m]['initial_cost']:,.0f}, "
            f"stop {s[m]['stop_reason_b'] if m == 'a+b' else s[m]['stop_reason_a']})"
        )
    print(f"multi-sink routed total: {s['multi_sink']['total_routed_cost']:,.0f}")
    print(f"results written to {a.out}")


def cmd_surface(a) -> None:
    import tomllib

    from .surface import build_cost_surface_from_config, save_cost_surface

    with open(a.config, "rb") as fh:
        table = tomllib.load(fh)["surface"]
    data_dir = a.data_dir or Path(a.config).parent / "data"
    s = build_cost_surface_from_config(table, data_dir)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save_cost_surface(s, a.out)
    print(f"cost surface: {s.metadata['valid_cells']} valid cells -> {a.out} (+ metadata .json)")


def cmd_candidate(a) -> None:
    from .candidate import build_candidate_network
    from .io import export_results, terminals_from_frames
    from .workflow import load_scenario, scenario_inputs

    scn, cfg, base = load_scenario(a.scenario)
    raster, em, sink, meta = scenario_inputs(scn, base)
    net = build_candidate_network(raster, terminals_from_frames(em, sink), cfg.routing)
    export_results(a.out, net, None, None, {"scenario": meta, "config": cfg.to_dict()})
    d = net.diagnostics
    print(
        f"candidate network: {d['candidate_nodes']} nodes, {d['candidate_edges']} edges, "
        f"{d['candidate_length_m'] / 1000:,.1f} km -> {a.out}"
    )


def cmd_optimise(a) -> None:
    from .config import WorkflowConfig, load_config
    from .io import export_results, read_candidate_graph, write_candidate_graph
    from .optimise import optimise_network

    cfg = load_config(a.config) if a.config else WorkflowConfig()
    _apply_overrides(cfg, a)
    g, sink = read_candidate_graph(a.candidate)
    res = optimise_network(g, sink, cfg.cost, cfg.optimisation)
    export_results(a.out, None, res, None, {"config": cfg.to_dict()})
    # node-link JSON of the final tree, readable by `evaluate` and `read_candidate_graph`
    write_candidate_graph(res.final_tree, Path(a.out) / "final_tree.json", sink)
    _print_summary(res)


def cmd_run(a) -> None:
    from .workflow import RegionalResult, load_scenario, run_scenario

    _, cfg, _ = load_scenario(a.scenario)
    _apply_overrides(cfg, a)
    w = run_scenario(a.scenario, a.out, cfg)
    if isinstance(w, RegionalResult):
        for sid, r in w.regions.items():
            print(f"region {sid}: {len(w.clustering.groups[sid])} emitters")
            _print_summary(r.optimisation)
        print(
            json.dumps(
                {
                    "total_cost": w.total_cost,
                    "empty_regions": [s for s, g in w.clustering.groups.items() if not g],
                    "timings_s": w.timings,
                    "peak_memory_mb": w.peak_memory_mb,
                },
                indent=1,
            )
        )
        return
    _print_summary(w.optimisation)
    print(json.dumps({"timings_s": w.timings, "peak_memory_mb": w.peak_memory_mb}, indent=1))
    if a.figures:
        from . import plotting as P

        out = Path(a.out)
        P.save(P.plot_candidate_network(w.candidate), out / "fig_candidate_network.png")
        P.save(P.plot_network(w.candidate, w.optimisation), out / "fig_optimised_network.png")
        P.save(P.plot_convergence({"search": w.optimisation}), out / "fig_convergence.png")


def cmd_evaluate(a) -> None:
    from .config import WorkflowConfig, load_config
    from .cost import model_to_dict
    from .evaluation import evaluate_network, marginal_emitter_costs
    from .io import read_candidate_graph, to_json

    cfg = load_config(a.config) if a.config else WorkflowConfig()
    g, sink = read_candidate_graph(a.network)
    ev = evaluate_network(g, sink, cfg.cost)
    mc = marginal_emitter_costs(g, sink, cfg.cost)
    out = {
        "total_cost": ev.total_cost,
        "cost_model": model_to_dict(cfg.cost),
        "built_length_m": ev.built_length,
        "tree_length_m": ev.tree_length,
        "total_supply_t_per_year": ev.total_supply,
        "edges": [vars(e) for e in ev.edges],
        "marginal_costs": [vars(m) for m in mc],
    }
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        to_json(out, a.out)
    print(
        json.dumps(
            {k: out[k] for k in ("total_cost", "built_length_m", "total_supply_t_per_year")},
            indent=1,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pipeline-routing",
        description=(
            "Geographical pipeline routing, candidate network construction and flow-dependent "
            "network optimisation with a pipeline construction cost model or a "
            "user-defined edge cost model."
        ),
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("example", help="run the self-contained synthetic demonstration")
    s.add_argument("--out", required=True, help="output directory")
    s.add_argument("--no-figures", action="store_true")
    s.set_defaults(func=cmd_example)

    s = sub.add_parser("surface", help="build a cost surface from a [surface] configuration")
    s.add_argument("config", help="TOML file with a [surface] table")
    s.add_argument("--data-dir", help="directory of the input layers (default: <config dir>/data)")
    s.add_argument("--out", required=True, help="output GeoTIFF")
    s.set_defaults(func=cmd_surface)

    s = sub.add_parser("candidate", help="build and export the candidate network of a scenario")
    s.add_argument("scenario", help="scenario TOML file")
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_candidate)

    s = sub.add_parser("optimise", help="optimise an existing candidate graph (node-link JSON)")
    s.add_argument("candidate", help="candidate_graph.json")
    s.add_argument("--config", help="TOML with [cost] / [optimisation]")
    s.add_argument("--out", required=True)
    _budget_args(s)
    s.set_defaults(func=cmd_optimise)

    s = sub.add_parser("run", help="run a scenario end to end (e.g. the German demonstration)")
    s.add_argument("scenario", help="scenario TOML file")
    s.add_argument("--out", required=True)
    s.add_argument("--figures", action="store_true")
    _budget_args(s)
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("evaluate", help="evaluate an existing tree network (node-link JSON)")
    s.add_argument("network", help="JSON with nodes (supply), edges (length) and 'sink'")
    s.add_argument("--config", help="TOML with [cost]")
    s.add_argument("--out", help="output JSON")
    s.set_defaults(func=cmd_evaluate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except (ValueError, FileNotFoundError, KeyError) as ex:
        print(f"error: {ex}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
