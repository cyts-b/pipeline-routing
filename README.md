# pipeline-routing

Geographical pipeline routing, candidate network construction, flow-dependent network
optimisation and construction cost assessment for point-to-sink transport networks, for
example CO₂ collection networks.

The package implements and extends the method of

> Yeates, C., Abdelshafy, A., Schmidt-Hattenberger, C., Walther, G. (2024).
> Industrial CO₂ transport in Germany: Comparison of pipeline routing scenarios.
> *International Journal of Greenhouse Gas Control* 137, 104225.
> https://doi.org/10.1016/j.ijggc.2024.104225

for arbitrary regions: any projected cost raster (or the layers to build one), any set of
emitters and one sink per network. The edge cost is replaceable. Besides the built-in
CO₂ pipeline construction cost, the optimiser accepts **user-defined edge cost models**:
Python functions or classes of flow, length and edge attributes, configured in TOML or
passed through the API ([docs/cost_models.md](docs/cost_models.md)).

![German cement and lime network](docs/figures/fig06_cement_lime_networks.png)
*Optimised networks for 81 German cement clinker and lime installations to three
hypothetical destinations (line width ∝ inner diameter). See
[docs/case_study_germany.md](docs/case_study_germany.md).*

**[→ Figure gallery](docs/figure_gallery.md)**: all 15 figures (cost surfaces, candidate
graphs, initial and optimised networks, algorithm comparisons, convergence, diameters,
marginal costs, regional networks, sensitivity, user-defined cost models) with captions,
units and regeneration instructions.

## Capabilities

- **Cost surfaces** from a base raster, multiplier layers (vector or mask rasters) and a
  slope factor, or a user-supplied raster.
- **Least-cost routing** on an 8-neighbour raster graph between each terminal and its *k*
  nearest neighbours.
- **Candidate networks**: merged routes with junctions, deterministic small-cycle pruning
  and contraction.
- **Network optimisation**: minimum-cost spanning tree under a concave, flow-dependent
  pipeline cost (Algorithm A edge exchanges, Algorithm B path insertions, multi-start A),
  with exact incremental evaluation and explicit time and evaluation budgets.
- **User-defined cost models**: any edge-additive cost of flow, length and edge
  attributes, written as a Python function or class and selected in the API or in TOML
  ([docs/cost_models.md](docs/cost_models.md)).
- **Assessment**: flows, continuous diameters, construction cost, built length and
  fixed-topology marginal cost per emitter; GeoPackage, CSV and JSON outputs.
- **Several sinks**: one network per sink, or an approximate regional pre-assignment.

## Installation

Requires Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone <repository-url> pipeline-routing && cd pipeline-routing
uv sync                          # creates .venv with the locked dependencies
uv run pipeline-routing --help
```

As a library in another project: `uv add /path/to/pipeline-routing` (or `pip install
/path/to/pipeline-routing`).

## Quick start

```bash
uv run pipeline-routing example --out outputs/example            # synthetic, ~10 s
uv run python case_studies/germany/run_case_study.py              # German scenarios, 3–4 min
```

The synthetic example (60 × 90 cells, 12 emitters) writes the candidate network, networks
optimised with A, A+B and multi-start, a three-sink regional pre-assignment, figures and a
summary.

**Reproduce everything** from the repository alone (no downloads or external data):

```bash
uv run python reproduce.py        # ~6 min, < 1 GB; checks results against the packaged reference
```

It runs the synthetic example, the German cost surface, candidate graphs and eight
scenarios, the comparison table, the custom cost model example and all figures. The long
optimisation benchmarks behind figures 8, 9 and 11 are not rerun; their packaged tables are
plotted ([details](docs/figure_gallery.md#regenerating-the-figures)).

## Workflow

![Candidate network construction](docs/figures/fig03_candidate_construction.png)
*From least-cost paths to the candidate graph (36 installations, regional window).*

1. **Cost surface**: dimensionless multipliers per cell.
   ![Cost surface](docs/figures/fig01_cost_surface.png)
2. **Routing**: least-cost paths (weight = multiplier × step length).
3. **Candidate graph**: merge, prune small cycles, contract.
4. **Optimisation**: spanning tree minimising Σ length × *p*(*aD²* + *bD* + *c*), where
   the diameter *D* follows from the flow.
5. **Assessment** and export.

Routing weight, physical length, construction cost, marginal capacity cost and heuristic
quality are different quantities; [docs/methodology.md](docs/methodology.md) defines them.

## Command line

| Command | Purpose |
|---|---|
| `pipeline-routing example --out DIR` | Synthetic demonstration |
| `pipeline-routing surface SURFACE.toml --out FILE.tif [--data-dir DIR]` | Build a cost surface |
| `pipeline-routing candidate SCENARIO.toml --out DIR` | Routing and candidate graph only |
| `pipeline-routing run SCENARIO.toml --out DIR [--figures]` | Full workflow |
| `pipeline-routing optimise GRAPH.json --out DIR [--config FILE]` | Optimise a given candidate graph |
| `pipeline-routing evaluate TREE.json [--out FILE]` | Flows and cost of a given tree |

Budgets and methods can be overridden: `--method a|a+b|multistart`, `--b-time-limit`,
`--b-max-evaluations`, `--multistart-starts`, `--no-limits`, …

A scenario file names the inputs and, optionally, the parameters:

```toml
[scenario]
name = "my_case"
cost_raster = "data/cost.tif"        # or: surface = "surface.toml"
sink = "harbour"

[scenario.emitters]
path = "data/emitters.csv"
id = "plant_id"
x = "lon"
y = "lat"
crs = "EPSG:4326"
supply = "co2_t_per_year"

[scenario.sinks]
path = "data/sinks.csv"
id = "name"
x = "x"
y = "y"
crs = "EPSG:25832"

[optimisation]
method = "a+b"
b_radius = 3
```

## Python interface

```python
from pipeline_routing import Terminals, WorkflowConfig, load_cost_raster, run_workflow

raster = load_cost_raster("data/cost.tif")
terminals = Terminals(ids=["E1", "E2", "S"], x=[...], y=[...], supply=[1.2e6, 0.8e6, 0.0], sink="S")
w = run_workflow(raster, terminals, WorkflowConfig(), out_dir="outputs/my_case")
print(w.optimisation.final_cost, w.optimisation.search_converged)
```

`run_scenario(path, out_dir)` runs a scenario file. The individual steps
(`build_cost_surface`, `build_raster_graph`, `build_candidate_network`,
`optimise_network`, `evaluate_network`, `marginal_emitter_costs`,
`assign_emitters_to_sinks`) are public and documented in their docstrings.

## User-defined cost models

Any edge-additive cost can replace the built-in pipeline cost without changing the
package: for example a power law, a minimum built length, or a cost that depends on
terrain or the raster routing weight. Write a function in your own project:

```python
# my_costs.py
def power_law(flow, length, k, exponent):
    return k * length * flow**exponent
```

and name it in the configuration:

```toml
[cost]
model = "my_costs.py:power_law"   # relative to this TOML file
unit = "EUR"

[cost.parameters]
k = 1.0
exponent = 0.6
```

```bash
uv run pipeline-routing optimise graph.json --config model.toml --out results
```

In Python, use `optimise_network(graph, sink, FunctionCostModel(power_law, {"k": 1.0,
"exponent": 0.6}))`. Algorithms A and B, multi-start, exhaustive enumeration, evaluation,
marginal costs and exports all work with such models, and diameters are optional.
[docs/cost_models.md](docs/cost_models.md) gives the requirements (edge additivity,
determinism, units, zero flow), a complete example project
([examples/custom_cost_model](examples/custom_cost_model)) and the security note: model
files are Python code and are executed.

## Optimisation

Algorithm A exchanges single edges until no exchange improves. Algorithm B inserts paths
of up to *r* candidate edges (default 3) and re-breaks the closed cycles, then resumes A.
Multi-start A repeats A from perturbed initial trees. The initial tree is by default the
minimum spanning tree under straight-line distance between node coordinates (routed length
for graphs without coordinates); the objective always uses routed length. Each stage has
time and evaluation budgets (defaults: A 600 s; B 60 s, 3 × 10⁶ evaluations) and reports
whether it converged or which limit stopped it.

![Convergence](docs/figures/fig08_convergence.png)
*Gap to the best objective found versus computation time on the six German networks; each
point is the final result of one benchmark run.*

In benchmarks on the six German networks (routed-length initial trees), B at radius 3
improved the A result in every case (0.02–0.8 %; up to 1.2 % with larger neighbourhoods
given enough budget). Multi-start A was the most effective use of additional computation on
most of these networks (up to 2.0 % below A+B, equal to it in one case), while multi-start
followed by B was best at equal budget on one of the larger networks. These findings come
from one case study and are not general. All results are local optima. See
[docs/optimisation.md](docs/optimisation.md) for the benchmarks, the comparison of the
current defaults and guidance on choosing a strategy.

## German demonstration

`case_studies/germany/` holds packaged data (8 MB; sources and attribution in
[its README](case_studies/germany/data/README.md)) and scenarios for 36 cement clinker
installations (19.6 Mt CO₂/yr) and for 81 cement clinker and lime installations
(28.5 Mt CO₂/yr), each to three hypothetical destinations (Dornum, Zevenaar/Elten,
Lubmin), plus a regional three-destination variant and a run on the construction cost
raster of the 2024 publication.

| Network (A+B, defaults) | Candidate edges | Built length | Investment | Per unit capacity |
|---|---|---|---|---|
| 36 installations → Dornum | 247 | 2 788 km | 1.47 bn EUR | 75 EUR per t/yr |
| 36 installations → Zevenaar/Elten | 249 | 2 778 km | 1.41 bn EUR | 72 EUR per t/yr |
| 36 installations → Lubmin | 250 | 3 009 km | 1.64 bn EUR | 83 EUR per t/yr |
| 81 installations → Dornum | 485 | 4 064 km | 2.06 bn EUR | 73 EUR per t/yr |
| 81 installations → Zevenaar/Elten | 477 | 3 938 km | 1.96 bn EUR | 69 EUR per t/yr |
| 81 installations → Lubmin | 479 | 4 129 km | 2.24 bn EUR | 79 EUR per t/yr |

The 36 and 81 installations occupy 32 and 68 distinct locations (supply nodes). Costs are
pipeline investment only (2010 coefficients × 1.36). Route alignments are indicative
corridors; the analysis is national-scale and illustrative. The destinations are
gas-network nodes used as transport end points; no CO₂ export, injection or storage
capacity is implied. These are demonstrations of the software with the stated inputs; they
are new case studies, not a reproduction of the published results, whose inputs and
settings differ.

## Documentation

| Document | Content |
|---|---|
| [docs/user_guide.md](docs/user_guide.md) | Own rasters, layers, emitters, sinks, candidate graphs and cost parameters |
| [docs/configuration.md](docs/configuration.md) | Every configuration key and default |
| [docs/cost_models.md](docs/cost_models.md) | User-defined cost models: interface, requirements, complete example |
| [docs/methodology.md](docs/methodology.md) | Method, cost model, definitions, assumptions and limitations |
| [docs/optimisation.md](docs/optimisation.md) | Algorithms A and B, neighbourhoods, multi-start, budgets, benchmarks |
| [docs/case_study_germany.md](docs/case_study_germany.md) | German demonstration and results |
| [docs/geographical_sensitivity.md](docs/geographical_sensitivity.md) | Sensitivity to geographic inputs and routing settings |
| [docs/performance.md](docs/performance.md) | Runtime, memory and scaling |
| [docs/figure_gallery.md](docs/figure_gallery.md) | All figures, captions and how to reproduce them |

## Development

```bash
uv run pytest                # unit, reference, regression and case-study tests
uv run ruff check . && uv run ruff format --check .
uv build                     # wheel and sdist
```

## Limitations

- One sink per optimised network; several sinks via separate networks or the approximate
  regional pre-assignment.
- Tree networks with continuous diameters; no pressure, booster or operating costs.
- Multipliers and cost coefficients are inputs from the literature, not project estimates.
- The optimisation heuristics return local optima; no global optimality is claimed.

## Citation

Please cite the article above and the software; see [CITATION.cff](CITATION.cff).
