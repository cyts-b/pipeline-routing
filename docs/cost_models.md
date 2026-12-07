# User-defined cost models

By default the optimiser minimises the pipeline construction cost of
[methodology.md](methodology.md) (`CostModel`). Any other edge cost can be used instead.
Supply it as a Python function or object, from your own code, without changing the
package. Everything else stays the same:

- candidate graph;
- flow computation;
- Algorithms A and B, multi-start and exhaustive enumeration;
- evaluation, marginal costs and exports.

## The model

A cost model maps one edge of the tree to a cost:

    cost(edge) = f(flow, length, attributes..., parameters...)

and the objective is the sum over all tree edges:

- `flow` is the quantity the edge carries towards the sink: the sum of the node supplies
  behind it. It is in the units of the node supplies (t/yr in the German demonstration).
- `length` is the edge's length attribute, in m for candidate graphs built by the package.
- `attributes` are further edge attributes that the model declares. Candidate graphs built
  by the package carry `routing_weight` (accumulated raster weight) and `euclidean`.
  Graphs you supply can carry any attribute.
- `parameters` are model constants from the configuration.

There are three ways to define a model:

| Form | Python API | TOML `[cost]` |
|---|---|---|
| Function `f(flow, length, **attributes, **parameters)` | `FunctionCostModel(f, parameters, attributes=...)`, or pass `f` directly if it has no parameters | `model = "my_costs.py:f"` with `[cost.parameters]` |
| Class with `edge_cost(self, flow, length, attrs)` | an instance (subclass `EdgeCostModel`) | `model = "my_costs.py:MyModel"`; the class is created with `**parameters` |
| Model object | the object | `model = "my_costs.py:MODEL"` (no parameters) |

`model` can also name an installed module (`"my_package.costs:f"`). A relative `.py` path
is resolved against the directory of the TOML file.

Optional `[cost]` keys:
- `attributes`: a list of edge attribute names;
- `unit`: the cost label in exports, default `"cost units"`;
- `flow_unit`: default `"supply units"`.

A class may also define `diameter(flow)`. The diameters then appear in the exports and
set the line widths in plots. Without it, the results contain no diameters and plots
scale line width by flow.

## Requirements for a cost function

The package checks some of these requirements and relies on the rest.

1. **Edge additivity.** The network cost must be the sum of independent edge costs. Each
   edge cost may depend only on that edge's flow, length and attributes. Costs that depend
   on several edges at once (for example a fixed cost per pipeline across junctions, or a
   cost per node) cannot be represented.
2. **Determinism.** The same arguments must always give the same value. The optimiser
   evaluates exchanges incrementally and compares the results with full recomputation. A
   random or stateful model breaks both.
3. **Finite, non-negative values.** Each value is checked. A negative, NaN or infinite
   value, or one that is not a number, stops the run with a `CostModelError` that names
   the edge.
4. **Zero flow and zero length cost nothing.** Edges without flow are the unused branches
   of the spanning tree, and they are never passed to the model. "Built" length and cost
   refer to edges with flow.
5. **Units.** Flow, length and parameters must use consistent units. The package does not
   convert them. The `unit` labels are documentation only.
6. **Trees.** The result is always a spanning tree of the candidate graph, from which the
   unused branches are dropped. This is the optimal network form for concave costs, which
   reward combining flows: for example `flow**β` with β ≤ 1, or a fixed cost per edge. For
   convex costs, which reward splitting flows, the best network in general contains loops
   that a tree cannot represent. The search then returns the best tree it finds.
7. **Local optima.** Algorithms A and B and multi-start return local optima for any model.
   `exhaustive_optimum` gives the exact optimum on very small graphs.

The initial spanning tree depends only on geometry (`initial_tree`), not on the cost
model.

**Security.** A model named in a configuration file is a Python module. Loading the
configuration imports that module and runs its code with the rights of the user. Use model
files only from sources you trust. The package does not evaluate formulas or expressions
from configuration files.

## Example: an independent project

The steps below create a separate project, install the package, define a power-law cost
with an edge attribute, configure it in TOML, optimise from the command line and inspect
the results.

The files of steps 2–4 are packaged in
[`examples/custom_cost_model/`](../examples/custom_cost_model/) and can be run in place
from the repository root (result: 558.9 M EUR, 111 km; figure 15 of the
[gallery](figure_gallery.md#user-defined-cost-models)):

```bash
uv run pipeline-routing optimise examples/custom_cost_model/graph.json \
    --config examples/custom_cost_model/model.toml --out outputs/custom_cost_model
```

**1. Create a project and install pipeline-routing.** Replace the path with your clone of
the repository, or use its Git URL (`"pipeline-routing @ git+https://…"`).

```bash
uv init --bare my-network && cd my-network
uv add /path/to/pipeline-routing
```

**2. Write the cost function** in `my_costs.py`: a fixed cost per metre plus a concave
flow term, scaled by a terrain factor on each edge.

```python
def terrain_power_law(flow, length, terrain, fixed, coefficient, exponent):
    """Cost of one edge: length x terrain x (fixed + coefficient x flow**exponent)."""
    return length * terrain * (fixed + coefficient * flow**exponent)
```

**3. Specify the model and its parameters** in `model.toml`.

```toml
[cost]
model = "my_costs.py:terrain_power_law"
attributes = ["terrain"]          # edge attributes passed to the function
unit = "EUR"
flow_unit = "t/yr"

[cost.parameters]
fixed = 300.0                     # EUR per m
coefficient = 2.0                 # EUR per m per (t/yr)**exponent
exponent = 0.6

[optimisation]
method = "a+b"
```

**4. Describe the candidate network** in `graph.json`. It has nodes with supplies (the
sink has none) and edges with `length` (m) and the declared attribute. Coordinates are
optional; they set the straight-line initial tree.

```json
{"directed": false, "multigraph": false, "graph": {}, "sink": "S",
 "nodes": [{"id": "S", "supply": 0, "x": 0, "y": 0},
           {"id": "J", "supply": 0, "x": 30000, "y": 0},
           {"id": "A", "supply": 400000, "x": 50000, "y": 15000},
           {"id": "B", "supply": 250000, "x": 50000, "y": -15000},
           {"id": "C", "supply": 100000, "x": 20000, "y": 25000}],
 "edges": [{"source": "S", "target": "J", "length": 31000, "terrain": 1.0},
           {"source": "J", "target": "A", "length": 26000, "terrain": 1.0},
           {"source": "J", "target": "B", "length": 27000, "terrain": 1.5},
           {"source": "A", "target": "B", "length": 31000, "terrain": 1.0},
           {"source": "S", "target": "C", "length": 34000, "terrain": 2.0},
           {"source": "C", "target": "A", "length": 33000, "terrain": 1.0},
           {"source": "C", "target": "J", "length": 27000, "terrain": 1.0}]}
```

**5. Run the optimisation.**

```bash
uv run pipeline-routing optimise graph.json --config model.toml --out results
```

**6. Inspect the results.**
- `results/summary.json`: objective, search statistics, units and the model with its
  parameters;
- `results/optimised_edges.csv`: one row per tree edge, with flow, cost and `terrain`;
- `results/marginal_costs.csv`: the cost each source adds to the fixed network;
- `results/final_tree.json`: the tree, which can be evaluated again under any model with
  `pipeline-routing evaluate results/final_tree.json --config model.toml`.

```bash
uv run python -c "
import json, pandas as pd
s = json.load(open('results/summary.json'))
print(s['optimisation']['final_cost'], s['units']['cost'])
print(pd.read_csv('results/optimised_edges.csv')[['u', 'v', 'flow', 'terrain', 'cost']])
"
```

The same `[cost]` table works in a full scenario file (`pipeline-routing run
scenario.toml`), which routes on a cost raster first. Those candidate edges carry
`length`, `routing_weight` and `euclidean`, so `attributes = ["routing_weight"]` makes the
raster routing weight available to the model.

### The same with the Python API

```python
from pipeline_routing import FunctionCostModel, optimise_network
from pipeline_routing.evaluation import marginal_emitter_costs
from pipeline_routing.io import read_candidate_graph

from my_costs import terrain_power_law

model = FunctionCostModel(
    terrain_power_law,
    parameters={"fixed": 300.0, "coefficient": 2.0, "exponent": 0.6},
    attributes=["terrain"],
    unit="EUR",
    flow_unit="t/yr",
)
graph, sink = read_candidate_graph("graph.json")
result = optimise_network(graph, sink, model)
print(result.final_cost, result.search_converged)
for e in result.evaluation.edges:
    print(e.u, "->", e.v, e.flow, e.cost)
for m in marginal_emitter_costs(result.final_tree, sink, model):
    print(m.emitter, m.cost)
```

A model as a class, for example one with its own diameter rule:

```python
import math

from pipeline_routing import EdgeCostModel


class PowerLawPipe(EdgeCostModel):
    unit = "EUR"
    flow_unit = "t/yr"

    def __init__(self, cost_per_m2, velocity=3.0, density=900.0):
        self.cost_per_m2 = cost_per_m2
        self.velocity, self.density = velocity, density

    def diameter(self, flow):
        mass_flow = flow * 1000 / (365 * 86400)
        return math.sqrt(4 * mass_flow / (math.pi * self.density * self.velocity))

    def edge_cost(self, flow, length, attrs):
        return self.cost_per_m2 * length * self.diameter(flow)
```

In TOML, `model = "my_costs.py:PowerLawPipe"` with `[cost.parameters] cost_per_m2 = 5000.0`.

## Support in the package

| Component | User-defined models |
|---|---|
| Algorithm A, Algorithm B, multi-start, `exhaustive_optimum` | supported; costs are evaluated incrementally and exactly |
| `evaluate_network`, `network_cost` | supported (full recomputation) |
| Marginal costs | supported; per flow unit instead of per t/yr |
| Regional pre-assignment (`assign_emitters_to_sinks`) | supported for models without edge attributes. The pre-assignment builds Euclidean trees, which have no other attributes; a model that needs attributes is rejected with an error |
| CLI `optimise`, `evaluate`, `run` and scenario files | supported through `[cost] model = ...` |
| Exports | `optimised_edges.csv` has columns `flow`, `cost`, the declared attributes, and `diameter_m` only if the model defines diameters; `marginal_costs.csv` has `marginal_cost_per_unit_flow`; `summary.json` gives the units and the model description |
| Plots | line width by diameter, or by flow if the model has no diameters |

Results with the default `CostModel` are unchanged, including column names and units.

A function model is slower than the built-in model, because each edge cost is a
Python function call with checks. On the German networks, a function that reproduces the
built-in cost needed 1.2–2.6 times the run time for the same search (see
[performance.md](performance.md)).
