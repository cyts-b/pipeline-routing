"""Geographical pipeline routing, candidate network construction, flow-dependent network
optimisation and pipeline construction cost assessment.

Scientific basis: Yeates, C., Abdelshafy, A., Schmidt-Hattenberger, C. and Walther, G.
(2024). Industrial CO2 transport in Germany: Comparison of pipeline routing scenarios.
International Journal of Greenhouse Gas Control 137, 104225. doi:10.1016/j.ijggc.2024.104225
"""

from .candidate import CandidateNetwork, Terminals, build_candidate_network
from .clustering import assign_emitters_to_sinks
from .config import OptimisationConfig, RoutingConfig, WorkflowConfig, load_config
from .cost import CostModel, CostModelError, EdgeCostModel, FunctionCostModel
from .evaluation import evaluate_network, marginal_emitter_costs, network_cost
from .flows import tree_flows
from .optimise import OptimisationResult, initial_spanning_tree, optimise_network
from .raster import CostRaster, build_raster_graph, load_cost_raster, save_cost_raster
from .routing import least_cost_paths, nearest_pairs
from .surface import LayerSpec, SlopeConfig, build_cost_surface, build_cost_surface_from_config
from .workflow import run_scenario, run_workflow

__version__ = "1.0.0"

__all__ = [
    "CandidateNetwork",
    "CostModel",
    "CostModelError",
    "EdgeCostModel",
    "FunctionCostModel",
    "CostRaster",
    "LayerSpec",
    "OptimisationConfig",
    "OptimisationResult",
    "RoutingConfig",
    "SlopeConfig",
    "Terminals",
    "WorkflowConfig",
    "assign_emitters_to_sinks",
    "build_candidate_network",
    "build_cost_surface",
    "build_cost_surface_from_config",
    "build_raster_graph",
    "evaluate_network",
    "initial_spanning_tree",
    "least_cost_paths",
    "load_config",
    "load_cost_raster",
    "marginal_emitter_costs",
    "nearest_pairs",
    "network_cost",
    "optimise_network",
    "run_scenario",
    "run_workflow",
    "save_cost_raster",
    "tree_flows",
]
