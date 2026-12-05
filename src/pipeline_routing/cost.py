"""Engineering construction cost model for single pipelines.

The model is the cost-adjusted Parker (2004) investment cost function used by
Yeates et al. (2024), Eq. (1)-(2):

    C = f_price * L * (a * D**2 + b * D + c)

with

* ``C``  construction (investment) cost of one pipeline segment, in the price basis
  of the coefficients multiplied by ``f_price`` (default: EUR 2010 x 1.36, i.e.
  approximately EUR July 2022),
* ``L``  routed pipeline length in kilometres,
* ``D``  inner pipeline diameter in metres,
* ``a, b, c`` the regression coefficients (default 996 820, 441 912, 223 522, EUR 2010 per km),
* ``f_price`` a price adjustment factor (default 1.36, European industrial producer price
  index, 2010 to July 2022).

The constant fixed cost per pipeline of Eq. (1) (545 537 EUR) is omitted, as in the
publication, because candidate networks contain many junction nodes that split one
physical pipeline into several segments.

The diameter follows from the transported mass flow at a constant flow velocity and
fluid density (defaults 3 m/s and 900 kg/m3, CO2 in the liquid or dense state at about
100 bar and 15 degC):

    D = sqrt(4 * m / (pi * rho * v)),     m = q * 1000 / (365 * 86400)

where ``q`` is the annual flow in tonnes per year and ``m`` the mass flow in kg/s.
Diameters are continuous (no commercial size classes).

Limitations: the model is a screening-level capital cost estimate. It does not perform
hydraulic design (pressure losses, booster stations, wall thickness), does not include
operating cost, compression or terrain-specific construction cost, and does not produce
levelised transport costs. Any routing cost multipliers of a raster are dimensionless
and are not monetary construction costs.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

SECONDS_PER_YEAR = 365.0 * 86400.0
"""Seconds in a 365-day year, used to convert annual flows to mass flows."""


@dataclass(frozen=True)
class CostModel:
    """Parameters of the pipeline construction cost model.

    Attributes:
        a: Quadratic diameter coefficient, cost per km per m^2.
        b: Linear diameter coefficient, cost per km per m. 441 912 is the published value;
            other values (for example 44 192) can be set for comparison studies.
        c: Diameter-independent coefficient, cost per km.
        price_factor: Multiplier applied to the coefficient price basis.
        density: Fluid density in kg/m3.
        velocity: Flow velocity in m/s.
        seconds_per_year: Seconds per year used for the t/yr to kg/s conversion.
        currency: Label of the resulting cost unit (documentation only).
    """

    a: float = 996_820.0
    b: float = 441_912.0
    c: float = 223_522.0
    price_factor: float = 1.36
    density: float = 900.0
    velocity: float = 3.0
    seconds_per_year: float = SECONDS_PER_YEAR
    currency: str = "EUR (2010 coefficients x price factor)"

    def __post_init__(self) -> None:
        for name in ("density", "velocity", "seconds_per_year", "price_factor"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"cost model parameter {name!r} must be positive, got {value!r}")
        for name in ("a", "b", "c"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"cost model coefficient {name!r} must be finite")

    def to_dict(self) -> dict:
        """Return the parameters as a plain dictionary."""
        return asdict(self)

    # ------------------------------------------------------------------ conversions
    def mass_flow(self, q_t_per_year: float) -> float:
        """Convert an annual flow (t/yr) to a mass flow (kg/s)."""
        return q_t_per_year * 1000.0 / self.seconds_per_year

    def diameter(self, q_t_per_year: float) -> float:
        """Inner diameter (m) required to carry ``q_t_per_year`` (t/yr)."""
        if q_t_per_year < 0:
            raise ValueError("flow must be non-negative")
        m = self.mass_flow(q_t_per_year)
        return math.sqrt(4.0 * m / (math.pi * self.density * self.velocity))

    def cost_per_km(self, diameter_m: float) -> float:
        """Construction cost per km for a pipeline of the given diameter (incl. price factor)."""
        d = diameter_m
        return self.price_factor * (self.a * d * d + self.b * d + self.c)

    def edge_cost(self, q_t_per_year: float, length_m: float) -> float:
        """Construction cost of one segment with flow ``q`` (t/yr) and routed length (m).

        Segments without flow (``q == 0``) or without length have zero cost. Flows must be
        computed so that segments carrying no supply are exactly zero (see
        :func:`pipeline_routing.flows.tree_flows`).
        """
        if q_t_per_year == 0.0 or length_m == 0.0:
            return 0.0
        return self.cost_per_km(self.diameter(q_t_per_year)) * (length_m / 1000.0)

    def edge_costs(self, q_t_per_year: np.ndarray, length_m: np.ndarray) -> np.ndarray:
        """Vectorised :meth:`edge_cost`."""
        q = np.asarray(q_t_per_year, dtype=float)
        length = np.asarray(length_m, dtype=float)
        if np.any(q < 0):
            raise ValueError("flows must be non-negative")
        d = np.sqrt(
            4.0 * (q * 1000.0 / self.seconds_per_year) / (math.pi * self.density * self.velocity)
        )
        c = self.price_factor * (self.a * d * d + self.b * d + self.c) * (length / 1000.0)
        return np.where((q == 0.0) | (length == 0.0), 0.0, c)


DEFAULT_COST_MODEL = CostModel()
"""The default cost model (coefficients of Yeates et al. 2024, Eq. 1, price factor 1.36)."""
