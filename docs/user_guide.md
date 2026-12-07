# User guide

This guide shows how to apply the package to your own region and data. Every input is
replaceable: the cost raster (or the layers it is built from), the emitters, the sink, the
candidate graph and the cost-model parameters. Paths in configuration files are relative to
the file that names them.

## 1. Inputs at a glance

| Input | Format | Requirement |
|---|---|---|
| Cost raster | GeoTIFF, one band | Projected CRS in metres, north-up, square cells; values are dimensionless cost multipliers (> 0); NoData, non-finite and non-positive cells are blocked by default |
| Emitters | CSV (or any table readable by pandas) | Identifier, coordinates in any CRS, annual quantity in t/yr |
| Sinks | CSV | Identifier and coordinates; one sink per optimised network |
| Cost surface (optional) | `[surface]` TOML table | Base raster, vector or mask layers with multipliers, optional slope raster |
| Candidate graph (optional) | node-link JSON | Nodes with `supply`, edges with `length`, top-level `sink` |

## 2. A user-supplied cost raster

```toml
# my_case.toml
[scenario]
name = "my_case"
cost_raster = "data/cost.tif"
sink = "harbour"

[scenario.emitters]
path = "data/emitters.csv"
id = "plant_id"
x = "lon"
y = "lat"
crs = "EPSG:4326"          # reprojected to the raster CRS
supply = "co2_t_per_year"
query = "sector == 'cement'"   # optional row selection (pandas query); '' = all rows

[scenario.sinks]
path = "data/sinks.csv"
id = "name"
x = "x"
y = "y"
crs = "EPSG:25832"
```

```bash
uv run pipeline-routing run my_case.toml --out outputs/my_case --figures
```

Without `[cost]`, `[routing]` and `[optimisation]` tables the defaults apply (see
[configuration.md](configuration.md)). Terminals are snapped to the nearest passable cell;
snap distances are reported in `terminals.csv` and `summary.json`. A terminal farther than
`routing.max_snap_distance` (default 2 km) from passable cells raises an error; within that
distance it is relocated and the omitted connection length is reported.

## 3. Building the cost surface from layers

Instead of `cost_raster`, a scenario may name a surface definition (`surface =
"surface.toml"`). The surface is the product of a base factor, the multipliers of all layers
touching a cell (overlaps multiply) and a slope factor:

```toml
[surface]
base = "population_class.tif"   # base factor = value ** base_exponent (class -1 -> 1)
base_exponent = 2.0
vector = "layers.gpkg"          # GeoPackage (or any OGR source) with named layers
slope_dn = "slope_dn.tif"       # optional

[surface.slope]
method = "relative_dn"          # or "fixed_angle"
factor_min = 1.0
factor_max = 20.0
nodata_values = [0]

[[surface.layers]]
name = "pipelines"
sources = ["gas_pipelines"]     # one or several layers of `vector`
multiplier = 0.25               # < 1 attracts routes, > 1 repels them
filters = [{ column = "DIAMETER", op = ">=", value = 350 }]

[[surface.layers]]
name = "protected_areas"
raster = "protected_mask.tif"   # mask on the base grid: cells with value > 0
multiplier = 10.0
```

Vector layers are rasterised with all touched cells (`all_touched = true`, the default) so
that thin features such as rivers and roads form continuous barriers or corridors. Large
polygon data sets can be supplied as mask rasters rasterised once at the modelling
resolution (as done for the German protected areas), which avoids storing and re-reading
the polygons. Build and inspect a surface without routing:

```bash
uv run pipeline-routing surface my_surface.toml --data-dir data --out outputs/cost.tif
```

The written GeoTIFF is accompanied by a JSON file with the layer statistics (cells per
layer, value summary, slope normalisation).

## 4. Cost-model parameters

```toml
[cost]
a = 996820.0          # cost per km per m^2 of inner diameter
b = 441912.0          # cost per km per m
c = 223522.0          # cost per km
price_factor = 1.36   # applied to all coefficients
density = 900.0       # kg/m^3
velocity = 3.0        # m/s
```

Inner diameter follows from the annual quantity *q*: *D* = √(4ṁ / (πρv)) with ṁ = *q* /
seconds per year. Edge cost = length (km) × price factor × (*a D²* + *b D* + *c*); edges
without flow cost nothing. The diameter is continuous; there are no standard sizes,
pressure losses or booster stations.

To optimise under a different cost (another cost equation, a minimum built length, a cost
that depends on further edge attributes, or a quantity other than money), write it as a
Python function and name it in `[cost]`:

```toml
[cost]
model = "my_costs.py:power_law"
[cost.parameters]
k = 1.0
exponent = 0.6
```

See [cost_models.md](cost_models.md) for the interface, the requirements and a complete
example.

## 5. Optimising your own candidate graph

Any connected graph can be optimised, for example a network digitised by hand or built
with other software. Write node-link JSON with node attribute `supply` (t/yr, zero for
junctions), edge attribute `length` (m) and a top-level `sink`:

```json
{"directed": false, "multigraph": false, "graph": {}, "sink": "S",
 "nodes": [{"id": "S", "supply": 0}, {"id": "E1", "supply": 1.2e6},
           {"id": "E2", "supply": 0.8e6}, {"id": "J", "supply": 0}],
 "edges": [{"source": "S", "target": "J", "length": 42000},
           {"source": "J", "target": "E1", "length": 18000},
           {"source": "J", "target": "E2", "length": 25000},
           {"source": "E1", "target": "E2", "length": 30000}]}
```

```bash
uv run pipeline-routing optimise graph.json --out outputs/graph [--config settings.toml]
uv run pipeline-routing evaluate outputs/graph/final_tree.json   # flows and cost of a tree
```

`pipeline-routing candidate SCENARIO.toml --out DIR` writes the candidate graph of a
scenario in this format (`candidate_graph.json`), so routing and optimisation can be run
and inspected separately.

## 6. Python interface

```python
import pandas as pd
from pipeline_routing import (
    CostModel,
    OptimisationConfig,
    RoutingConfig,
    Terminals,
    WorkflowConfig,
    load_cost_raster,
    run_workflow,
)

raster = load_cost_raster("data/cost.tif")
em = pd.read_csv("data/emitters_projected.csv")  # coordinates in the raster CRS
terminals = Terminals(
    ids=[*em["id"], "S"],
    x=[*em["x"], 512_300.0],
    y=[*em["y"], 5_903_100.0],
    supply=[*em["t_per_year"], 0.0],
    sink="S",
)
config = WorkflowConfig(
    cost=CostModel(price_factor=1.0),
    routing=RoutingConfig(neighbours=10),
    optimisation=OptimisationConfig(method="a+b", b_radius=4),
)
w = run_workflow(raster, terminals, config, out_dir="outputs/py_case")
r = w.optimisation
print(r.final_cost, r.evaluation.built_length, r.stop_reason_a, r.stop_reason_b)
```

The individual steps are available as functions: `build_raster_graph`,
`build_candidate_network`, `optimise_network`, `evaluate_network`,
`marginal_emitter_costs`, `assign_emitters_to_sinks`; `build_cost_surface` combines
in-memory arrays into a surface. Each function documents its arguments and units in its
docstring.

## 7. Several sinks

A single optimised network always has one sink. For several sinks, either run one scenario
per sink (separate alternatives, as in the German comparison) or use the approximate
regional pre-assignment:

```toml
[scenario]
name = "regional"
surface = "surface.toml"
regional_sinks = ["S1", "S2", "S3"]   # instead of `sink`
```

Emitters are assigned to sinks by a capacity-dependent Euclidean rule; each region is then
routed and optimised as a single-sink network on the same raster graph. The result is the
sum of regional networks, not a global multi-sink optimum.

## 8. Outputs

| File | Content |
|---|---|
| `network.gpkg` | Layers `nodes`, `candidate_edges`, `initial_tree`, `optimised_network` (geometry, flow, diameter, cost), `terminals` |
| `optimised_edges.csv` | Edge list of the final tree with length, routing weight, flow, diameter and cost |
| `marginal_costs.csv` | Fixed-topology marginal investment per emitter (see [methodology.md](methodology.md)) |
| `terminals.csv` | Terminal positions before and after snapping |
| `candidate_graph.json` | Candidate graph (node-link JSON) |
| `summary.json` | Configuration, objective after each search stage, stop reasons, evaluations, timings, peak memory, candidate diagnostics |

Units: lengths in m, flows in t/yr, diameters in m, costs in the cost-model currency.
