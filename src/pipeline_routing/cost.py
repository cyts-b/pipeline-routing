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

import importlib
import importlib.util
import inspect
import math
import sys
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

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

    attributes = ()
    """Edge attributes used by the model (none); see :class:`EdgeCostModel`."""
    flow_unit = "t/yr"
    """Unit of the supplies and flows."""

    @property
    def unit(self) -> str:
        """Unit of the cost (the currency label)."""
        return self.currency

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

    def edge_cost(
        self, q_t_per_year: float, length_m: float, attrs: Mapping[str, Any] | None = None
    ) -> float:
        """Construction cost of one segment with flow ``q`` (t/yr) and routed length (m).

        ``attrs`` is accepted for interface compatibility with :class:`EdgeCostModel`
        and ignored.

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


# ---------------------------------------------------------------------- user-defined models
class CostModelError(ValueError):
    """Invalid user-defined cost model, configuration or cost value."""


class EdgeCostModel:
    """Base class of user-defined edge cost models.

    A model maps the flow of one tree edge, its length and optionally further edge
    attributes to a non-negative cost. The network objective is the sum of the edge
    costs (edge additivity). Subclasses implement :meth:`edge_cost`; everything else is
    optional.

    Requirements (see ``docs/cost_models.md``):

    * deterministic: the same arguments always give the same value;
    * finite and non-negative values;
    * edges with zero flow or zero length are not passed to the model and cost nothing;
    * consistent units: ``flow`` in the units of the node supplies, ``length`` in the
      units of the length attribute (m for candidate networks built by the package).

    Attributes:
        attributes: Names of further edge attributes passed to :meth:`edge_cost` in
            ``attrs``. Every edge must carry them.
        unit: Label of the cost unit, used in exports.
        flow_unit: Label of the flow unit, used in exports.
    """

    attributes: tuple[str, ...] = ()
    unit: str = "cost units"
    flow_unit: str = "supply units"

    def edge_cost(self, flow: float, length: float, attrs: Mapping[str, Any]) -> float:
        """Cost of one edge with ``flow > 0`` and ``length > 0``."""
        raise NotImplementedError

    def diameter(self, flow: float) -> float | None:
        """Optional physical size of an edge (for example a pipe diameter); ``None`` if
        the model has no such quantity."""
        return None

    def to_dict(self) -> dict[str, Any]:
        """Description written to result summaries."""
        return {
            "model": f"{type(self).__module__}.{type(self).__qualname__}",
            "attributes": list(self.attributes),
            "unit": self.unit,
            "flow_unit": self.flow_unit,
        }


class FunctionCostModel(EdgeCostModel):
    """Edge cost model from a plain Python function.

    The function is called as ``func(flow, length, **attrs, **parameters)``: the flow
    and length of the edge, the declared edge ``attributes`` and the model
    ``parameters`` as keyword arguments, for example::

        def power_law(flow, length, k, exponent):
            return k * length * flow**exponent

        model = FunctionCostModel(power_law, {"k": 1.0, "exponent": 0.6})

    Missing or unknown parameters are reported when the model is created.
    """

    def __init__(
        self,
        func: Callable[..., float],
        parameters: Mapping[str, Any] | None = None,
        attributes: tuple[str, ...] | list[str] = (),
        unit: str = "cost units",
        flow_unit: str = "supply units",
        name: str | None = None,
    ) -> None:
        if not callable(func):
            raise CostModelError(f"cost function {func!r} is not callable")
        self.func = func
        self.parameters = dict(parameters or {})
        self.attributes = tuple(attributes)
        self.unit = str(unit)
        self.flow_unit = str(flow_unit)
        self.name = (
            name or f"{getattr(func, '__module__', '?')}.{getattr(func, '__qualname__', func)}"
        )
        clash = (set(self.attributes) & set(self.parameters)) | (
            {"flow", "length"} & (set(self.attributes) | set(self.parameters))
        )
        if clash:
            raise CostModelError(
                f"cost model names used more than once (flow, length, attributes, "
                f"parameters): {sorted(clash)}"
            )
        try:
            inspect.signature(func).bind(
                1.0, 1.0, **dict.fromkeys(self.attributes, 0.0), **self.parameters
            )
        except TypeError as ex:
            raise CostModelError(
                f"cost function {self.name} cannot be called as "
                f"func(flow, length, **attributes, **parameters) with attributes "
                f"{list(self.attributes)} and parameters {sorted(self.parameters)}: {ex}"
            ) from None
        except ValueError:  # no signature available (some builtins): checked at first call
            pass

    def edge_cost(self, flow: float, length: float, attrs: Mapping[str, Any]) -> float:
        return self.func(flow, length, **attrs, **self.parameters)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.name,
            "parameters": dict(self.parameters),
            "attributes": list(self.attributes),
            "unit": self.unit,
            "flow_unit": self.flow_unit,
        }


CostModelLike = CostModel | EdgeCostModel | Callable[..., float]
"""Anything accepted as a cost model: see :func:`as_cost_model`."""


def is_default_model(model: Any) -> bool:
    """True for the built-in pipeline model (exact type :class:`CostModel`)."""
    return type(model) is CostModel


def as_cost_model(model: Any) -> Any:
    """Normalise a cost model argument.

    Accepts :class:`CostModel`, any object with an ``edge_cost(flow, length, attrs)``
    method (normally an :class:`EdgeCostModel` subclass) or a plain function, which is
    wrapped in a :class:`FunctionCostModel` without parameters.
    """
    if model is None:
        return DEFAULT_COST_MODEL
    if isinstance(model, CostModel) or callable(getattr(model, "edge_cost", None)):
        return model
    if callable(model):
        return FunctionCostModel(model)
    raise CostModelError(
        f"{model!r} is not a cost model: expected a CostModel, an object with "
        f"edge_cost(flow, length, attrs) or a function"
    )


def model_attributes(model: Any) -> tuple[str, ...]:
    """Edge attributes a model needs."""
    return tuple(getattr(model, "attributes", ()) or ())


def model_unit(model: Any) -> str:
    return str(getattr(model, "unit", "cost units"))


def model_flow_unit(model: Any) -> str:
    return str(getattr(model, "flow_unit", "supply units"))


def model_diameter(model: Any, flow: float) -> float | None:
    """Diameter of an edge with ``flow`` if the model defines one, else ``None``.
    Zero for zero flow."""
    f = getattr(model, "diameter", None)
    if f is None or getattr(type(model), "diameter", None) is EdgeCostModel.diameter:
        return None  # the base class defines no diameter
    if flow == 0.0:
        return 0.0
    d = f(flow)
    return None if d is None else float(d)


def model_to_dict(model: Any) -> dict[str, Any]:
    f = getattr(model, "to_dict", None)
    return f() if callable(f) else {"model": repr(model)}


def checked_edge_cost(
    model: Any, flow: float, length: float, attrs: Mapping[str, Any], edge: Any = None
) -> float:
    """Edge cost of a user-defined model with the package conventions applied.

    Zero flow or zero length gives zero without calling the model; any other result
    must be a finite, non-negative number.
    """
    if flow == 0.0 or length == 0.0:
        return 0.0
    c = model.edge_cost(flow, length, attrs)
    try:
        c = float(c)
    except (TypeError, ValueError):
        raise CostModelError(
            f"cost model returned {c!r} (not a number) for edge {edge!r} "
            f"(flow {flow!r}, length {length!r})"
        ) from None
    if not (math.isfinite(c) and c >= 0.0):
        raise CostModelError(
            f"cost model returned {c!r} for edge {edge!r} (flow {flow!r}, length {length!r}); "
            "costs must be finite and non-negative"
        )
    return c


def edge_attribute_values(model: Any, data: Mapping[str, Any], edge: Any = None) -> dict:
    """The declared attributes of one edge; error if any is missing."""
    names = model_attributes(model)
    if not names:
        return {}
    missing = [n for n in names if n not in data]
    if missing:
        raise CostModelError(
            f"edge {edge!r} lacks attribute(s) {missing} required by the cost model"
        )
    return {n: data[n] for n in names}


def _load_object(spec: str, base_dir: Path | None) -> Any:
    """Resolve ``"module:name"`` or ``"path/to/file.py:name"``.

    This imports and executes user code.
    """
    if ":" not in spec:
        raise CostModelError(
            f"cost model {spec!r} must be given as 'module:name' or 'file.py:name'"
        )
    target, name = spec.rsplit(":", 1)
    if target.endswith(".py"):
        path = Path(target)
        if not path.is_absolute() and base_dir is not None:
            path = Path(base_dir) / path
        path = path.resolve()
        if not path.is_file():
            raise CostModelError(f"cost model file not found: {path}")
        mod_name = f"_pipeline_routing_cost_{abs(hash(str(path)))}"
        module = sys.modules.get(mod_name)
        if module is None:
            spec_ = importlib.util.spec_from_file_location(mod_name, path)
            module = importlib.util.module_from_spec(spec_)
            sys.modules[mod_name] = module
            try:
                spec_.loader.exec_module(module)
            except Exception:
                del sys.modules[mod_name]
                raise
    else:
        try:
            module = importlib.import_module(target)
        except ImportError as ex:
            raise CostModelError(f"cannot import cost model module {target!r}: {ex}") from None
    obj = module
    for part in name.split("."):
        if not hasattr(obj, part):
            raise CostModelError(f"{target!r} has no attribute {name!r}")
        obj = getattr(obj, part)
    return obj


COST_MODEL_KEYS = {"model", "parameters", "attributes", "unit", "flow_unit"}


def cost_model_from_config(table: Mapping[str, Any], base_dir: str | Path | None = None) -> Any:
    """Build the cost model of a ``[cost]`` configuration table.

    Without a ``model`` key the table holds :class:`CostModel` fields. With
    ``model = "module:name"`` or ``model = "file.py:name"`` (a path relative to
    ``base_dir``), ``name`` is

    * a function: wrapped in :class:`FunctionCostModel` with ``parameters``,
      ``attributes``, ``unit`` and ``flow_unit``;
    * a class: instantiated with ``**parameters``; ``attributes``, ``unit`` and
      ``flow_unit`` override the instance's values if given;
    * a model object: used as is (no ``parameters`` allowed).

    Loading a model imports and runs the named Python code.
    """
    table = dict(table)
    if "model" not in table:
        extra = COST_MODEL_KEYS & set(table)
        if extra:
            raise CostModelError(f"[cost] keys {sorted(extra)} require a 'model' key")
        names = set(CostModel.__dataclass_fields__)
        unknown = set(table) - names
        if unknown:
            raise ValueError(f"unknown key(s) in [cost]: {', '.join(sorted(unknown))}")
        return CostModel(**table)
    unknown = set(table) - COST_MODEL_KEYS
    if unknown:
        raise CostModelError(
            f"unknown key(s) in [cost] with a user-defined model: {', '.join(sorted(unknown))} "
            "(model parameters belong in [cost.parameters])"
        )
    spec = table["model"]
    if not isinstance(spec, str):
        raise CostModelError("[cost] model must be a string 'module:name' or 'file.py:name'")
    params = table.get("parameters", {})
    if not isinstance(params, Mapping):
        raise CostModelError("[cost.parameters] must be a table")
    attrs = table.get("attributes", ())
    if isinstance(attrs, str) or not all(isinstance(a, str) for a in attrs):
        raise CostModelError("[cost] attributes must be a list of edge attribute names")
    obj = _load_object(spec, Path(base_dir) if base_dir is not None else None)
    opts = {k: table[k] for k in ("unit", "flow_unit") if k in table}
    if inspect.isclass(obj):
        try:
            model = obj(**params)
        except TypeError as ex:
            raise CostModelError(
                f"cannot create {spec} with parameters {dict(params)}: {ex}"
            ) from None
        for k, v in opts.items():
            setattr(model, k, v)
        if "attributes" in table:
            model.attributes = tuple(attrs)
    elif callable(getattr(obj, "edge_cost", None)):
        if params:
            raise CostModelError(f"{spec} is a model object; parameters cannot be applied")
        model = obj
    elif callable(obj):
        model = FunctionCostModel(obj, params, attrs, name=spec, **opts)
    else:
        raise CostModelError(f"{spec} is neither a function, a class nor a cost model object")
    if not callable(getattr(model, "edge_cost", None)):
        raise CostModelError(f"{spec} does not provide edge_cost(flow, length, attrs)")
    return model
