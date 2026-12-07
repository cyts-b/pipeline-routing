# Configuration reference

Scenario files are TOML. Unknown keys are rejected, so a misspelt parameter raises an
error instead of being ignored. Command-line options of `run` and `optimise` override the
`[optimisation]` budgets (`--method`, `--a-time-limit`, `--b-time-limit`,
`--b-max-evaluations`, `--b-max-trees-per-path`, `--multistart-starts`,
`--multistart-seed`, `--multistart-time-limit`, `--no-limits`).

## `[scenario]`

| Key | Meaning |
|---|---|
| `name` | Label written to the outputs |
| `cost_raster` *or* `surface` | GeoTIFF of multipliers, or a TOML file with a `[surface]` table (data paths relative to its `data/` directory) |
| `sink` *or* `regional_sinks` | Sink identifier (single network) or list of sink identifiers (regional pre-assignment) |
| `[scenario.emitters]` | `path`, `id`, `x`, `y`, `crs`, `supply` (t/yr), optional `query` (pandas expression) |
| `[scenario.sinks]` | `path`, `id`, `x`, `y`, `crs` |

## `[cost]`

| Key | Default | Meaning |
|---|---|---|
| `a`, `b`, `c` | 996 820, 441 912, 223 522 | Cost per km = *p*(*aD²* + *bD* + *c*), *D* in m |
| `price_factor` | 1.36 | *p*, applied to all coefficients |
| `density` | 900 | kg/m³ |
| `velocity` | 3.0 | m/s |
| `seconds_per_year` | 31 536 000 | t/yr → kg/s |
| `currency` | text | Label only |

User-defined model (see [cost_models.md](cost_models.md)); the keys above are then not
used:

| Key | Default | Meaning |
|---|---|---|
| `model` | — | `"file.py:name"` (relative to the TOML file) or `"module:name"`: a function `f(flow, length, **attributes, **parameters)`, a class with `edge_cost(flow, length, attrs)` (created with `**parameters`) or a model object. Loading runs this Python code |
| `[cost.parameters]` | empty | Model parameters, passed unchanged |
| `attributes` | `[]` | Edge attributes passed to the model |
| `unit` | `"cost units"` | Cost label in exports |
| `flow_unit` | `"supply units"` | Flow label in exports |

## `[routing]`

| Key | Default | Meaning |
|---|---|---|
| `invalid_cells` | `"block"` | `"block"` or `"fallback"` for NoData / non-positive cells |
| `fallback_cost` | 100 | Multiplier of invalid cells under `"fallback"` |
| `neighbours` | 14 | *k* nearest terminals connected by least-cost paths |
| `max_snap_distance` | 2000 | m; maximum relocation of a terminal to a passable cell |
| `cycle_area_limit` | 5 × 10⁷ | m²; cycles enclosing less are pruned (0 disables pruning) |
| `cycle_min_nodes`, `cycle_max_nodes` | 3, 6 | Size range of prunable cycles |
| `max_pruning_rounds` | 100 | Safety cap (pruning stops at convergence) |
| `connect_components` | false | Join disconnected candidate components with extra paths, instead of raising an error |
| `max_simultaneous_sources` | 1 | Single-source searches held in memory at once |

## `[optimisation]`

| Key | Default | Meaning |
|---|---|---|
| `method` | `"a+b"` | `"a"`, `"a+b"` or `"multistart"` |
| `initial_tree` | `"euclidean"` | Weight of the initial minimum spanning tree: `"euclidean"` (straight-line distance between end nodes; falls back to `"length"` with a warning if the graph has neither `euclidean` edge attributes nor `x`/`y` node coordinates), `"length"` (routed length), `"routing_weight"`, `"unit"`. The objective always uses routed length |
| `strategy` | `"steepest"` | `"steepest"` or `"first"` improvement |
| `relative_tolerance` | 10⁻¹² | Minimum relative improvement of an accepted move |
| `a_time_limit`, `a_max_evaluations` | 600 s, 5 × 10⁷ | Budget of the initial Algorithm A stage |
| `b_radius` | 3 | Maximum hops of a path inserted by Algorithm B (fixed rule) |
| `b_targets` | `"all"` | Path end points: `"all"` nodes or `"supply"` nodes only |
| `b_neighbourhood` | `"fixed"` | `"fixed"` radius or bounded `"growing"` radius |
| `b_min_targets`, `b_max_radius` | 3, 6 | Growing rule: grow from 1 until ≥ `b_min_targets` supply nodes are reached, at most `b_max_radius` |
| `b_path_weight` | `"length"` | Weight of inserted shortest paths: `"length"`, `"euclidean"`, `"hop"` |
| `b_time_limit`, `b_max_evaluations` | 60 s, 3 × 10⁶ | Budget of the B stage (including resumed A moves) |
| `b_max_trees_per_path` | 2 × 10⁵ | Cap on spanning trees evaluated per inserted path |
| `b_skip_redundant` | true | Skip trees already covered by a converged Algorithm A (exact) |
| `multistart_starts` | 10 | Starts including the unperturbed one |
| `multistart_seed` | 0 | Seed of the perturbations |
| `multistart_perturbation` | 0.5 | Initial-tree weights × U(1 − *p*, 1 + *p*) for every start after the unperturbed start 0 |
| `multistart_time_limit`, `multistart_max_evaluations` | 60 s, none | Budget of the additional starts |

A budget value of `None` in Python (or `--no-limits` on the command line) removes the
limit. Every result reports for each stage whether it converged or which limit stopped it.

## `[surface]`

| Key | Meaning |
|---|---|
| `base` | Base raster (defines the grid, CRS and domain) |
| `base_exponent` | Base factor = base value ^ exponent (default 2) |
| `vector` | Vector dataset holding the layers named in `sources` |
| `slope_dn` | Optional slope raster (EU-DEM DN convention: slope = arccos(DN / 250)) |
| `[surface.slope]` | `method` (`"relative_dn"`, `"fixed_angle"`), `factor_min`, `factor_max`, `dn_flat`, `nodata_values`, `reference_dn_min`, `reference_dn_max`, `angle_max`, `missing` (`"invalid"`, `"factor_min"`) |
| `[[surface.layers]]` | `name`, `multiplier`, and either `sources` (vector layer names, with optional `filters`, `all_touched`, `simplify`) or `raster` (aligned mask, value > 0 = inside) |

Filters are `{column, op, value}` with `op` in `==, !=, in, not_in, >, >=, <, <=`, combined
with AND. All rasters must share the base grid exactly; a misaligned raster raises an error.
