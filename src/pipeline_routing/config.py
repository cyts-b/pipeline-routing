"""Configuration objects and TOML loading.

Every scientifically meaningful parameter of the workflow is exposed here. Configuration
files use TOML with one table per section, for example::

    [cost]
    b = 441912.0

    [optimisation]
    method = "a+b"
    b_time_limit = 60.0

Unknown keys are rejected so that misspelt parameters do not pass silently.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from .cost import CostModel, CostModelLike, cost_model_from_config, model_to_dict

INITIAL_TREE_WEIGHTS = ("length", "euclidean", "unit", "routing_weight")
METHODS = ("a", "a+b", "multistart")
STRATEGIES = ("steepest", "first")
B_TARGETS = ("all", "supply")
B_NEIGHBOURHOODS = ("fixed", "growing")
B_PATH_WEIGHTS = ("length", "euclidean", "hop")


def _check_limit(name: str, value: float | int | None, integer: bool = False) -> None:
    if value is None:
        return
    if integer and (not isinstance(value, int) or isinstance(value, bool)):
        raise ValueError(f"{name} must be an integer or None")
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be positive or None (unlimited), got {value!r}")


@dataclass
class OptimisationConfig:
    """Settings of the network optimisation.

    Budgets set to ``None`` are unlimited. Time limits are in seconds.

    Attributes:
        method: ``"a"`` (Algorithm A only), ``"a+b"`` (Algorithm A, then Algorithm B with
            Algorithm A resumed after each successful B move) or ``"multistart"``
            (Algorithm A from several perturbed initial spanning trees).
        initial_tree: Edge weight of the initial minimum spanning tree: ``"euclidean"``
            (straight-line distance between the edge's end nodes; default),
            ``"length"`` (routed length), ``"routing_weight"`` or ``"unit"``. Only the
            start is affected; the objective always uses the routed length. Graphs without
            Euclidean information fall back to ``"length"`` with a warning.
        strategy: ``"steepest"`` (best improving move per pass) or ``"first"`` (first
            improving move in canonical order).
        relative_tolerance: A move is accepted only if it lowers the cost by more than
            ``relative_tolerance * cost``. The default 1e-12 is three to four orders of
            magnitude above the rounding error of incremental cost differences (~1e-16
            relative), so pure rounding noise and exact ties are never accepted.
        a_time_limit, a_max_evaluations: Budget of the initial Algorithm A stage.
        b_radius: Hop radius of the Algorithm B neighbourhood (fixed rule).
        b_targets: ``"all"`` nodes or only ``"supply"`` nodes as path targets.
        b_neighbourhood: ``"fixed"`` radius or bounded ``"growing"`` radius.
        b_min_targets, b_max_radius: Parameters of the bounded growing rule: the radius
            grows from 1 until at least ``b_min_targets`` supply nodes (other than the
            source) are inside, but never beyond ``b_max_radius``.
        b_path_weight: Weight of the shortest paths inserted by Algorithm B.
        b_time_limit, b_max_evaluations: Budget of the Algorithm B stage, including
            Algorithm A moves resumed during that stage.
        b_max_trees_per_path: Cap on the spanning trees evaluated per inserted path.
        b_skip_redundant: Skip trees that keep at most one inserted edge. These are the
            current tree or single exchanges already covered by a converged Algorithm A,
            so the skip is exact; it is applied only after Algorithm A has converged.
        multistart_starts: Number of starts including the unperturbed one.
        multistart_seed: Seed of the perturbation generator.
        multistart_perturbation: Initial tree weights are multiplied by factors drawn
            uniformly from ``[1 - p, 1 + p]``.
        multistart_time_limit, multistart_max_evaluations: Budget of the additional starts.
    """

    method: str = "a+b"
    initial_tree: str = "euclidean"
    strategy: str = "steepest"
    relative_tolerance: float = 1e-12
    a_time_limit: float | None = 600.0
    a_max_evaluations: int | None = 50_000_000
    b_radius: int = 3
    b_targets: str = "all"
    b_neighbourhood: str = "fixed"
    b_min_targets: int = 3
    b_max_radius: int = 6
    b_path_weight: str = "length"
    b_time_limit: float | None = 60.0
    b_max_evaluations: int | None = 3_000_000
    b_max_trees_per_path: int | None = 200_000
    b_skip_redundant: bool = True
    multistart_starts: int = 10
    multistart_seed: int = 0
    multistart_perturbation: float = 0.5
    multistart_time_limit: float | None = 60.0
    multistart_max_evaluations: int | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Raise ``ValueError`` for invalid settings."""
        choices = {
            "method": METHODS,
            "initial_tree": INITIAL_TREE_WEIGHTS,
            "strategy": STRATEGIES,
            "b_targets": B_TARGETS,
            "b_neighbourhood": B_NEIGHBOURHOODS,
            "b_path_weight": B_PATH_WEIGHTS,
        }
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")
        if not (0 <= self.relative_tolerance < 1e-3):
            raise ValueError("relative_tolerance must be in [0, 1e-3)")
        for name in ("a_time_limit", "b_time_limit", "multistart_time_limit"):
            _check_limit(name, getattr(self, name))
        for name in (
            "a_max_evaluations",
            "b_max_evaluations",
            "b_max_trees_per_path",
            "multistart_max_evaluations",
        ):
            _check_limit(name, getattr(self, name), integer=True)
        for name in ("b_radius", "b_min_targets", "b_max_radius", "multistart_starts"):
            v = getattr(self, name)
            if not isinstance(v, int) or v < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not (0 <= self.multistart_perturbation < 1):
            raise ValueError("multistart_perturbation must be in [0, 1)")

    def to_dict(self) -> dict[str, Any]:
        """Plain dictionary of the settings."""
        return asdict(self)


@dataclass
class RoutingConfig:
    """Settings of raster routing and candidate network construction.

    Attributes:
        invalid_cells: ``"block"`` makes NoData, non-finite and non-positive cells
            impassable; ``"fallback"`` replaces them by ``fallback_cost``.
        fallback_cost: Cost multiplier of invalid cells under ``"fallback"``.
        neighbours: Number of nearest neighbours (Euclidean) for which least-cost paths
            are proposed per terminal; capped at ``n - 1``.
        max_snap_distance: Maximum distance (m) from a terminal to the centre of the
            passable cell it is assigned to. Terminals outside the passable coverage are
            relocated to the nearest passable cell only within this distance; farther
            terminals raise an error. Relocation distances are reported as omitted
            connection length.
        cycle_area_limit: Small cycles with an enclosed node-polygon area below this limit
            (m^2) are pruned.
        cycle_min_nodes, cycle_max_nodes: Size range (nodes) of prunable cycles.
        max_pruning_rounds: Safety cap on pruning rounds (pruning normally stops earlier,
            at convergence).
        connect_components: If true, disconnected parts of the candidate network are
            joined by additional least-cost paths between their closest terminals; if
            false, a disconnected candidate network raises an error with a diagnostic.
        max_simultaneous_sources: Number of single-source searches whose distance and
            predecessor arrays are held in memory at the same time.
    """

    invalid_cells: str = "block"
    fallback_cost: float = 100.0
    neighbours: int = 14
    max_snap_distance: float = 2_000.0
    cycle_area_limit: float = 50e6
    cycle_min_nodes: int = 3
    cycle_max_nodes: int = 6
    max_pruning_rounds: int = 100
    connect_components: bool = False
    max_simultaneous_sources: int = 1

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Raise ``ValueError`` for invalid settings."""
        if self.invalid_cells not in ("block", "fallback"):
            raise ValueError("invalid_cells must be 'block' or 'fallback'")
        if not (math.isfinite(self.fallback_cost) and self.fallback_cost > 0):
            raise ValueError("fallback_cost must be positive")
        if self.neighbours < 1:
            raise ValueError("neighbours must be at least 1")
        if self.max_snap_distance < 0:
            raise ValueError("max_snap_distance must be non-negative")
        if not (3 <= self.cycle_min_nodes <= self.cycle_max_nodes):
            raise ValueError("require 3 <= cycle_min_nodes <= cycle_max_nodes")
        if self.cycle_area_limit < 0:
            raise ValueError("cycle_area_limit must be non-negative")
        if self.max_pruning_rounds < 1 or self.max_simultaneous_sources < 1:
            raise ValueError("max_pruning_rounds and max_simultaneous_sources must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        """Plain dictionary of the settings."""
        return asdict(self)


@dataclass
class WorkflowConfig:
    """Complete configuration of an end-to-end run."""

    cost: CostModelLike = field(default_factory=CostModel)
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    optimisation: OptimisationConfig = field(default_factory=OptimisationConfig)

    def to_dict(self) -> dict[str, Any]:
        """Nested plain dictionary of all settings."""
        return {
            "cost": model_to_dict(self.cost),
            "routing": self.routing.to_dict(),
            "optimisation": self.optimisation.to_dict(),
        }


def _build(cls: type, table: dict[str, Any], section: str) -> Any:
    names = {f.name for f in fields(cls)}
    unknown = set(table) - names
    if unknown:
        raise ValueError(f"unknown key(s) in [{section}]: {', '.join(sorted(unknown))}")
    return cls(**table)


def _cost(table: dict[str, Any], clean, base_dir) -> CostModelLike:
    if "model" in table:  # parameters are passed to the user's model unchanged
        return cost_model_from_config(table, base_dir)
    return _build(CostModel, clean(table), "cost")


def config_from_dict(data: dict[str, Any], base_dir: str | Path | None = None) -> WorkflowConfig:
    """Build a :class:`WorkflowConfig` from a nested dictionary (TOML layout).

    ``"none"`` (case-insensitive) or ``false`` for a budget means unlimited. A ``[cost]``
    table with a ``model`` key selects a user-defined cost model
    (:func:`~pipeline_routing.cost.cost_model_from_config`); a relative ``file.py`` path
    in it is resolved against ``base_dir``. Loading such a model runs its Python code.
    """
    allowed = {"cost", "routing", "optimisation"}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"unknown configuration section(s): {', '.join(sorted(unknown))}")

    def clean(table: dict[str, Any]) -> dict[str, Any]:
        out = {}
        for k, v in table.items():
            if isinstance(v, str) and v.lower() == "none":
                v = None
            if v is False and (
                k.endswith("_limit") or k.endswith("_evaluations") or k.endswith("_per_path")
            ):
                v = None
            out[k] = v
        return out

    return WorkflowConfig(
        cost=_cost(data.get("cost", {}), clean, base_dir),
        routing=_build(RoutingConfig, clean(data.get("routing", {})), "routing"),
        optimisation=_build(
            OptimisationConfig, clean(data.get("optimisation", {})), "optimisation"
        ),
    )


def load_config(path: str | Path) -> WorkflowConfig:
    """Load a TOML configuration file. Sections other than cost/routing/optimisation
    (for example ``[scenario]``) are ignored here and can be read by the caller."""
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    return config_from_dict(
        {k: v for k, v in data.items() if k in ("cost", "routing", "optimisation")},
        base_dir=Path(path).parent,
    )
