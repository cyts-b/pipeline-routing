"""Analytical checks of the engineering cost model."""

import math

import numpy as np
import pytest

from pipeline_routing.cost import SECONDS_PER_YEAR, CostModel


def test_mass_flow_and_diameter_analytical():
    cm = CostModel()
    q = 1_000_000.0  # t/yr
    m = q * 1000.0 / (365 * 24 * 3600)
    assert cm.mass_flow(q) == pytest.approx(m, rel=1e-15)
    assert m == pytest.approx(31.709791983764585, rel=1e-14)
    # D = sqrt(m / (v * pi/4 * rho)), written independently
    d = (m / (3.0 * math.pi * 0.25 * 900.0)) ** 0.5
    assert cm.diameter(q) == pytest.approx(d, rel=1e-12)
    assert cm.diameter(q) == pytest.approx(0.12228, abs=1e-4)


def test_published_equation_two_coefficients():
    cm = CostModel()
    assert cm.price_factor * cm.a == pytest.approx(1_355_675.2, rel=1e-12)
    assert cm.price_factor * cm.b == pytest.approx(601_000.32, rel=1e-12)
    assert cm.price_factor * cm.c == pytest.approx(303_989.92, rel=1e-12)


def test_edge_cost_formula():
    cm = CostModel()
    q, length = 2.5e6, 12_345.0
    d = cm.diameter(q)
    expected = 1.36 * (length / 1000) * (996820 * d**2 + 441912 * d + 223522)
    assert cm.edge_cost(q, length) == pytest.approx(expected, rel=1e-12)


def test_zero_flow_and_zero_length_cost_nothing():
    cm = CostModel()
    assert cm.edge_cost(0.0, 10_000.0) == 0.0
    assert cm.edge_cost(1e6, 0.0) == 0.0
    # a tiny positive flow still pays the diameter-independent cost
    assert cm.edge_cost(1e-9, 1000.0) == pytest.approx(1.36 * 223522, rel=1e-6)


def test_alternative_linear_coefficient_is_ordinary_parameter():
    q, length = 1e6, 1000.0
    c1 = CostModel().edge_cost(q, length)
    c2 = CostModel(b=44_192.0).edge_cost(q, length)
    d = CostModel().diameter(q)
    assert c1 - c2 == pytest.approx(1.36 * (441_912 - 44_192) * d, rel=1e-12)


def test_configurable_density_velocity_and_price():
    q = 1e6
    base = CostModel()
    assert CostModel(velocity=1.5).diameter(q) == pytest.approx(base.diameter(q) * math.sqrt(2))
    assert CostModel(density=450).diameter(q) == pytest.approx(base.diameter(q) * math.sqrt(2))
    assert CostModel(price_factor=1.0).edge_cost(q, 1000) == pytest.approx(
        base.edge_cost(q, 1000) / 1.36
    )
    assert base.seconds_per_year == SECONDS_PER_YEAR


def test_vectorised_matches_scalar():
    cm = CostModel()
    q = np.array([0.0, 1.0, 1e5, 3.3e6, 2e7])
    length = np.array([1000.0, 0.0, 2500.0, 10.0, 1e5])
    v = cm.edge_costs(q, length)
    s = [cm.edge_cost(a, b) for a, b in zip(q, length, strict=True)]
    np.testing.assert_allclose(v, s, rtol=1e-14)


@pytest.mark.parametrize("bad", [{"density": 0}, {"velocity": -1}, {"price_factor": float("nan")}])
def test_invalid_parameters(bad):
    with pytest.raises(ValueError):
        CostModel(**bad)


def test_negative_flow_rejected():
    with pytest.raises(ValueError):
        CostModel().diameter(-1.0)
