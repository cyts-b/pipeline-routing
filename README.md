# pipeline-routing

Geographical pipeline routing, candidate network construction, flow-dependent network
optimisation and construction cost assessment for point-to-sink transport networks
(for example CO₂ collection networks).

The package implements the method of

> Yeates, C., Abdelshafy, A., Schmidt-Hattenberger, C., Walther, G. (2024).
> Industrial CO₂ transport in Germany: Comparison of pipeline routing scenarios.
> *International Journal of Greenhouse Gas Control* 137, 104225.
> https://doi.org/10.1016/j.ijggc.2024.104225

for arbitrary regions: any projected cost raster, any set of emitters and one sink per
network. See [`CITATION.cff`](CITATION.cff) for how to cite the software.

## Method

1. **Cost surface** (`surface`): a raster of dimensionless construction-cost multipliers,
   either supplied directly or built from a base raster (for example population class,
   raised to an exponent), cumulative multipliers of rasterised vector layers (protected
   areas, existing pipelines, roads, railways, rivers, lakes, …) and a slope factor.
2. **Least-cost routing** (`raster`, `routing`): the raster becomes a sparse
   8-neighbour graph whose edge weight is the mean multiplier of the two cells times the
   physical step length (unit: multiplier × m). Each terminal is connected to its *k*
   nearest terminals (default 14, deduplicated) by Dijkstra least-cost paths. Invalid
   (NoData) cells are blocked by default.
3. **Candidate network** (`candidate`): paths are merged at shared cells, short cycles
   (3–6 nodes, enclosed area ≤ 50 km²) are pruned deterministically until no further
   change, and degree-2 chains are contracted. Edges keep routed length, routing weight
   and cell sequence; parallel alternatives are preserved.
4. **Network optimisation** (`optimise`): a spanning tree of the candidate graph that
   minimises the flow-dependent construction cost. Start: minimum spanning tree by routed
   length. *Algorithm A*: steepest-descent edge exchanges along fundamental cycles.
   *Algorithm B* (optional, on by default): inserts least-length paths of up to *r*
   (default 3) edges between tree nodes and removes edges from the resulting cycles; A is
   resumed after each accepted B move. Optional seeded *multi-start A*. All searches use
   exact incremental cost evaluation (validated against full recomputation) and have time
   and evaluation budgets; the stop reason of each stage is reported.
5. **Cost model** (`cost`): annual capacity *q* (t/yr) gives the mass flow and, with
   density ρ and velocity *v*, the inner diameter *D* = √(4ṁ / (πρv)). Cost per km:
   *p* · (*a D²* + *b D* + *c*), default *a* = 996 820, *b* = 441 912, *c* = 223 522
   (EUR/km, 2010), price factor *p* = 1.36, ρ = 900 kg/m³, *v* = 3 m/s, continuous
   diameter. Edges without flow cost nothing. All parameters are configurable.
6. **Regional pre-assignment** (`clustering`, optional): capacity-dependent Euclidean
   assignment of emitters to several sinks. This is an approximate pre-assignment, not a
   global multi-sink optimisation; each region is then designed as a single-sink network.

Outputs include edge flows, diameters and costs, built length, marginal (stand-alone)
cost per emitter, search statistics, timings and peak memory.

## Installation

Requires Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                  # creates .venv with the locked dependencies
uv run pipeline-routing --help
```

## Quick start

A self-contained synthetic example (60 × 90 cells, 12 emitters) runs in a few seconds:

```bash
uv run pipeline-routing example --out outputs/example
```

It writes the candidate network, optimised networks (A, A+B, multi-start), a regional
pre-assignment to three sinks, figures and a summary into `outputs/example`.

## Command line

| Command | Purpose |
|---|---|
| `pipeline-routing example --out DIR` | Synthetic demonstration |
| `pipeline-routing surface CONFIG.toml --out FILE.tif [--data-dir DIR]` | Build a cost surface |
| `pipeline-routing candidate SCENARIO.toml --out DIR` | Routing and candidate network only |
| `pipeline-routing optimise CANDIDATE.json --out DIR` | Optimise a candidate graph (node-link JSON with `sink`) |
| `pipeline-routing run SCENARIO.toml --out DIR [--figures]` | Full workflow |
| `pipeline-routing evaluate NETWORK.json [--out FILE]` | Flows and cost of a given tree |

Budgets can be overridden on the command line (`--a-time-limit`, `--b-time-limit`,
`--b-max-evaluations`, `--method multistart`, …); `--no-limits` removes all budgets.

### Scenario file

```toml
[scenario]
name = "example"
cost_raster = "cost.tif"          # or: surface = "surface.toml"
sink = "S1"

[scenario.emitters]
path = "emitters.csv"
id = "id"
x = "lon"
y = "lat"
crs = "EPSG:4326"                 # transformed to the raster CRS
supply = "t_per_year"
query = ""                        # optional pandas query to select rows

[scenario.sinks]
path = "sinks.csv"
id = "id"
x = "x"
y = "y"
crs = "EPSG:3035"

[cost]                            # optional; defaults as above
[routing]                         # neighbours, invalid_cells, max_snap_distance, cycle_* …
[optimisation]                    # method = "a" | "a+b" | "multistart", budgets, b_radius …
```

Paths are relative to the scenario file. Unknown keys are rejected. The cost raster must
be in a projected CRS with north-up, non-rotated cells. Terminals are snapped to the
nearest valid cell; snap distances are reported, and a terminal farther than
`max_snap_distance` from valid cells is reported as relocated with the omitted connection
length.

### Outputs of `run`

`network.gpkg` (layers `nodes`, `candidate_edges`, `initial_tree`, `optimised_network`,
`terminals`), `optimised_edges.csv`, `marginal_costs.csv`, `terminals.csv`,
`candidate_graph.json` (node-link JSON), `summary.json` and, with `--figures`, PNG figures.
Costs are in the cost model's currency unit, lengths in m, flows in t/yr, diameters in m.

## Python interface

```python
from pipeline_routing import (
    CostModel,
    OptimisationConfig,
    build_candidate_network,
    build_raster_graph,
    load_cost_raster,
    optimise_network,
)
```

`run_scenario(path, out_dir)` runs a scenario file; `run_workflow(raster, terminals,
config, out_dir)` runs the same steps on in-memory inputs. Every module and public
function is documented in its docstring.

## German case study

`case_studies/germany/` contains a demonstration for 36 German cement clinker
installations (mean verified emissions 2015–2017, about 19.6 Mt CO₂/yr) and three
hypothetical destinations, each run as a separate single-sink network: Dornum (North Sea
landfall), Zevenaar/Elten (Dutch border) and Lubmin (Baltic coast). The destinations are
gas-network nodes used as transport end points; no CO₂ export, injection or storage
capacity is implied.

```bash
uv run pipeline-routing run case_studies/germany/dornum.toml --out outputs/germany/dornum --figures
uv run pipeline-routing run case_studies/germany/zevenaar_elten.toml --out outputs/germany/zevenaar_elten --figures
uv run pipeline-routing run case_studies/germany/lubmin.toml --out outputs/germany/lubmin --figures
uv run python case_studies/germany/compare_scenarios.py outputs/germany
```

Each run takes about 16 s and below 1 GB of memory on a laptop. The three scenarios use
the same cost surface (`surface.toml`), built from the packaged layers in
`case_studies/germany/data/` (sources and attribution in its `README.md`;
`prepare_data.py` regenerates them from the original downloads).
`reference_raster_dornum.toml` uses the construction cost raster of the 2024 publication
instead.

Results with default settings (A+B; costs in EUR, 2010 coefficients × 1.36):

| Sink | Network cost (bn) | Built length (km) | Candidate graph (nodes / edges) |
|---|---|---|---|
| Dornum | 1.49 | 2 854 | 202 / 281 |
| Zevenaar/Elten | 1.44 | 2 891 | 203 / 282 |
| Lubmin | 1.64 | 2 978 | 193 / 267 |
| Dornum, publication raster | 1.43 | 2 699 | 197 / 274 |

All searches converged within their budgets; Algorithm B found no further improvement
after A in these instances. A multi-start search (10 starts) for Dornum found a tree
0.35 % cheaper, so the A+B results are local optima. These figures are a demonstration of
the software with the stated inputs and settings. They are not a reproduction of the
results of the publication, whose inputs, emitter set and settings differ.

## Development

```bash
uv run pytest            # unit, reference and regression tests
uv run ruff check .
uv run ruff format --check .
```

`tests/data/` holds reference networks, rasters and clustering instances used to check
the optimiser (including exhaustive optima of small instances), the routing and the
pre-assignment.

## Limitations

- Single sink per optimised network; multi-sink cases use the approximate pre-assignment.
- Continuous diameters, no pressure or booster modelling, no operating costs.
- Construction cost multipliers and the cost model are inputs; the defaults follow the
  2024 publication and are not a cost estimate for a specific project.
- The heuristics (A, B, multi-start) do not guarantee a global optimum.
