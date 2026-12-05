"""Smoke tests of the German case-study inputs shipped in ``case_studies/germany``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pipeline_routing.config import WorkflowConfig, config_from_dict
from pipeline_routing.flows import check_flow_conservation, tree_flows
from pipeline_routing.workflow import load_scenario, run_scenario, scenario_inputs

CASE = Path(__file__).resolve().parents[1] / "case_studies" / "germany"

pytestmark = pytest.mark.skipif(
    not (CASE / "data" / "construction_raster_reference.tif").exists(),
    reason="German case-study data not present",
)


def test_scenarios_share_inputs():
    """The three sink scenarios differ only in the sink."""
    loaded = {
        s: load_scenario(CASE / f"{s}.toml")[0] for s in ("dornum", "zevenaar_elten", "lubmin")
    }
    sinks = {s: scn.pop("sink") for s, scn in loaded.items()}
    for scn in loaded.values():
        scn.pop("name", None)
    a, b, c = loaded.values()
    assert a == b == c
    assert sorted(sinks.values()) == ["400003", "803013", "813115"]


def test_emitter_table():
    scn, _, base = load_scenario(CASE / "reference_raster_dornum.toml")
    raster, em, sink, meta = scenario_inputs(scn, base)
    assert meta["n_emitters"] == 36
    assert meta["total_supply_t_per_year"] == pytest.approx(19_648_451.67, abs=1)
    valid = raster.valid_mask()
    r, c = raster.cell_index(np.asarray(em["x"]), np.asarray(em["y"]))
    assert valid[r, c].all()
    rs, cs = raster.cell_index(np.array([sink["x"]]), np.array([sink["y"]]))
    assert valid[rs, cs].all()


def test_reference_raster_subset_run(tmp_path):
    cfg: WorkflowConfig = config_from_dict(
        {"optimisation": {"method": "a+b", "a_time_limit": 60, "b_time_limit": 20}}
    )
    res = run_scenario(CASE / "reference_raster_subset.toml", tmp_path, cfg)
    opt, cand = res.optimisation, res.candidate
    assert cand.diagnostics["relocated_terminals"] == []
    assert cand.diagnostics["omitted_connection_length_m"] == 0.0
    assert opt.final_cost <= opt.initial_cost
    assert opt.stop_reason_a == "converged"
    flows = tree_flows(opt.final_tree, opt.sink)
    check_flow_conservation(opt.final_tree, flows, opt.sink)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["scenario"]["n_emitters"] == 6
    assert summary["scenario"]["sink"] == "803013"
