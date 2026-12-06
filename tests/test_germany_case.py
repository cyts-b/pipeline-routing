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


@pytest.mark.parametrize("group", ["clinker", "cement_lime"])
def test_scenarios_share_inputs(group):
    """The three sink scenarios of a group differ only in the sink."""
    loaded = {
        s: load_scenario(CASE / f"{group}_{s}.toml") for s in ("dornum", "zevenaar_elten", "lubmin")
    }
    sinks = {s: v[0].pop("sink") for s, v in loaded.items()}
    for scn, _, _ in loaded.values():
        scn.pop("name", None)
    (a, ca, _), (b, cb, _), (c, cc, _) = loaded.values()
    assert a == b == c
    assert ca.to_dict() == cb.to_dict() == cc.to_dict()
    assert sorted(sinks.values()) == ["400003", "803013", "813115"]


@pytest.mark.parametrize(
    ("name", "n", "total"),
    [
        ("reference_raster_clinker_dornum", 36, 19_648_451.67),
        ("cement_lime_dornum", 81, 28_459_146.0),
    ],
)
def test_emitter_table(name, n, total):
    scn, _, base = load_scenario(CASE / f"{name}.toml")
    if "surface" in scn:  # avoid building the surface: check points on the reference raster
        scn = {**scn, "cost_raster": "data/construction_raster_reference.tif"}
        del scn["surface"]
    raster, em, sink, meta = scenario_inputs(scn, base)
    assert meta["n_emitters"] == n
    assert meta["total_supply_t_per_year"] == pytest.approx(total, abs=1)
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


def test_surface_masks_and_layers():
    """Packaged surface inputs: aligned rasters and the expected protected-area masks."""
    import rasterio

    shapes = set()
    for f in (
        "population_class_600m.tif",
        "slope_dn_600m.tif",
        "protected_areas_600m.tif",
        "national_parks_600m.tif",
    ):
        with rasterio.open(CASE / "data" / f) as ds:
            shapes.add((ds.transform, ds.width, ds.height, ds.crs.to_epsg()))
            if "600m.tif" in f and ("protected" in f or "parks" in f):
                assert int((ds.read(1) > 0).sum()) > 0
    assert len(shapes) == 1
