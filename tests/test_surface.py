"""Cost surface construction and slope transformations."""

import geopandas as gpd
import numpy as np
import pytest
from affine import Affine
from shapely.geometry import LineString, box

from pipeline_routing.surface import (
    LayerSpec,
    SlopeConfig,
    build_cost_surface,
    slope_degrees_from_dn,
    slope_factor,
)

T = Affine(100, 0, 0, 0, -100, 1000)
CRS = "EPSG:3035"


def test_dn_conversion_matches_documented_table():
    # EU-DEM slope DN conversion table: DN -> degrees
    table = {0: 90.0, 50: 78.5, 100: 66.4, 150: 53.1, 200: 36.9, 225: 25.8, 245: 11.5, 250: 0.0}
    for dn, deg in table.items():
        assert slope_degrees_from_dn(np.array([dn]))[0] == pytest.approx(deg, abs=0.05)
    assert np.isnan(slope_degrees_from_dn(np.array([251.0]))[0])


def test_relative_dn_is_linear_in_dn_not_angle():
    dn = np.array([100.0, 175.0, 250.0])
    f, meta = slope_factor(dn, SlopeConfig())
    np.testing.assert_allclose(f, [20.0, 10.5, 1.0])
    assert (meta["dn_min"], meta["dn_max"]) == (100.0, 250.0)
    g, _ = slope_factor(dn, SlopeConfig(method="fixed_angle"))
    ang = slope_degrees_from_dn(dn)
    np.testing.assert_allclose(g, 1 + 19 * ang / 90)
    # midpoint in DN is not the midpoint in angle
    assert abs(f[1] - (1 + 19 * (ang[1] - ang[2]) / (ang[0] - ang[2]))) > 1.0


def test_nodata_excluded_from_normalisation():
    dn = np.array([0.0, 150.0, 200.0, 250.0, 255.0])
    f, meta = slope_factor(dn, SlopeConfig())
    assert meta["dn_min"] == 150.0 and meta["dn_max"] == 250.0
    assert np.isnan(f[0]) and np.isnan(f[4])
    assert meta["valid_cells"] == 3


def test_constant_slope_raster():
    f, meta = slope_factor(np.full(4, 250.0), SlopeConfig())
    assert meta["constant_slope"] and np.all(f == 1.0)


def test_reference_normalisation_for_cross_region_comparison():
    cfg = SlopeConfig(reference_dn_min=0, reference_dn_max=250)
    a, ma = slope_factor(np.array([200.0, 250.0]), cfg)
    b, mb = slope_factor(np.array([100.0, 200.0]), cfg)
    assert a[0] == b[1] == pytest.approx(1 + 19 * 50 / 250)
    assert ma["normalisation"] == mb["normalisation"] == "reference"
    c, mc = slope_factor(
        np.array([100.0, 240.0]), SlopeConfig(reference_dn_min=150, reference_dn_max=250)
    )
    assert c[0] == 20.0 and mc["clipped_cells"] == 1
    with pytest.raises(ValueError):
        SlopeConfig(reference_dn_min=10)


def base_grid():
    b = np.ones((10, 10))
    b[0, :] = 2
    b[9, 9] = np.nan
    return b


def test_multipliers_cumulative_and_domain():
    road = gpd.GeoDataFrame(geometry=[LineString([(0, 550), (1000, 550)])], crs=CRS)
    park = gpd.GeoDataFrame(
        {"kind": ["np", "other"]}, geometry=[box(0, 0, 300, 1000), box(800, 0, 1000, 200)], crs=CRS
    )
    layers = [
        (LayerSpec("roads", ["r"], 3.0), road),
        (
            LayerSpec(
                "parks", ["p"], 30.0, filters=[{"column": "kind", "op": "==", "value": "np"}]
            ),
            park,
        ),
    ]
    s = build_cost_surface(base_grid(), T, CRS, layers, base_exponent=2.0)
    v = s.raster.values
    assert v[0, 5] == 4.0  # base 2 squared
    assert v[4, 1] == pytest.approx(90.0) or v[5, 1] == pytest.approx(90.0)  # road x park overlap
    assert v[8, 8] == 1.0 and np.isnan(v[9, 9])  # filtered polygon ignored; NoData outside domain
    assert s.metadata["layers"][1]["features"] == 1
    assert s.metadata["valid_cells"] == 99


def test_all_touched_rule():
    line = gpd.GeoDataFrame(geometry=[LineString([(0, 0), (1000, 1000)])], crs=CRS)
    a = build_cost_surface(np.ones((10, 10)), T, CRS, [(LayerSpec("l", ["l"], 10.0), line)])
    b = build_cost_surface(
        np.ones((10, 10)), T, CRS, [(LayerSpec("l", ["l"], 10.0, all_touched=False), line)]
    )
    ma, mb = a.raster.values == 10, b.raster.values == 10
    assert mb.sum() > 0 and ma.sum() > mb.sum() and not (mb & ~ma).any()


def test_slope_applied_and_missing_handling():
    dn = np.full((10, 10), 250.0)
    dn[2, 2] = 100.0
    dn[3, 3] = 0.0  # NoData inside the domain
    s = build_cost_surface(np.ones((10, 10)), T, CRS, slope_dn=dn)
    assert s.raster.values[2, 2] == 20.0 and np.isnan(s.raster.values[3, 3])
    assert s.metadata["slope"]["domain_cells_without_slope"] == 1
    s2 = build_cost_surface(
        np.ones((10, 10)), T, CRS, slope_dn=dn, slope=SlopeConfig(missing="factor_min")
    )
    assert s2.raster.values[3, 3] == 1.0


def test_numeric_filters():
    pipes = gpd.GeoDataFrame(
        {"DIAMETER": ["350", "300", "NULL", "1000"], "VIRTUAL": ["0", "0", "0", "1"]},
        geometry=[LineString([(50, y), (950, y)]) for y in (150, 350, 550, 750)],
        crs=CRS,
    )
    spec = LayerSpec(
        "p",
        ["p"],
        0.25,
        filters=[
            {"column": "VIRTUAL", "op": "!=", "value": 1},
            {"column": "DIAMETER", "op": ">=", "value": 350},
        ],
    )
    s = build_cost_surface(np.ones((10, 10)), T, CRS, [(spec, pipes)])
    assert s.metadata["layers"][0]["features"] == 1


def test_raster_mask_layer_equals_vector_layer(tmp_path):
    """A mask raster gives the same surface as the vector layer it was rasterised from."""
    import rasterio

    from pipeline_routing.surface import build_cost_surface_from_config, rasterise_layer

    base = np.ones((10, 10))
    poly = gpd.GeoDataFrame(geometry=[box(150, 250, 620, 780)], crs=CRS)
    mask = rasterise_layer(poly, T, base.shape, CRS)
    vec = build_cost_surface(base, T, CRS, [(LayerSpec("p", ["x"], 10.0), poly)])
    ras = build_cost_surface(
        base, T, CRS, [(LayerSpec("p", raster="m.tif", multiplier=10.0), mask.astype(float))]
    )
    np.testing.assert_array_equal(vec.raster.values, ras.raster.values)
    # through the configuration loader (aligned rasters on disk)
    prof = dict(driver="GTiff", height=10, width=10, count=1, crs=CRS, transform=T)
    with rasterio.open(tmp_path / "base.tif", "w", dtype="float32", **prof) as ds:
        ds.write(base.astype("float32"), 1)
    with rasterio.open(tmp_path / "m.tif", "w", dtype="uint8", **prof) as ds:
        ds.write(mask.astype("uint8"), 1)
    table = {
        "base": "base.tif",
        "base_exponent": 1.0,
        "layers": [{"name": "p", "raster": "m.tif", "multiplier": 10.0}],
    }
    s = build_cost_surface_from_config(table, tmp_path)
    np.testing.assert_array_equal(s.raster.values, vec.raster.values)
    assert s.metadata["layers"][0]["cells_touched_in_domain"] == int(mask.sum())
    with pytest.raises(ValueError, match="raster layer"):
        LayerSpec("p", ["x"], 2.0, raster="m.tif")
    with pytest.raises(ValueError, match="needs vector sources"):
        LayerSpec("p", multiplier=2.0)
