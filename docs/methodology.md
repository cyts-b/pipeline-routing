# Methodology

The workflow designs a tree-shaped transport network that collects a fluid (for example
CO₂) from point sources and delivers it to one sink. It follows the method of Yeates et al.
(2024) and generalises it to arbitrary regions and inputs.

```
cost surface ──► raster graph ──► least-cost paths ──► candidate graph ──► optimised tree
 (multipliers)    (8-neighbour)     (k nearest pairs)    (merge, prune)     (A, B, multi-start)
```

## 1. Cost surface

A raster of dimensionless construction-cost multipliers (figure 1, figure 2). It is either
supplied directly or built from

- a base factor, for example population class raised to an exponent (default 2), so that
  routing through dense settlement is expensive;
- multiplier layers rasterised from vector data or supplied as masks: existing pipeline
  corridors (< 1, attractive), roads and railways, rivers and lakes, protected areas and
  national parks (> 1); overlapping layers multiply;
- a slope factor between 1 and 20, linear in the slope raster's digital number between the
  observed minimum and maximum (`relative_dn`) or by fixed angle classes (`fixed_angle`).

## 2. Least-cost routing

The raster becomes an 8-neighbour graph. The weight of a step is the mean multiplier of the
two cells times the step length (cell size, or cell size × √2 diagonally). Each terminal is
connected to its *k* nearest terminals (Euclidean, default *k* = 14) by Dijkstra least-cost
paths. Invalid cells are blocked (or given a fallback multiplier).

## 3. Candidate graph

The least-cost paths are merged where they share cells; every cell where paths meet or
split becomes a junction (figure 3). Small cycles (3–6 nodes, enclosing less than 50 km²)
are removed by deleting their longest edge, dangling junction branches are removed and
degree-2 junctions are contracted, repeated until nothing changes. The result is a sparse,
connected graph whose edges keep their routed length, routing weight and cell sequence.
Parallel alternatives that survive pruning are kept: the candidate graph contains many
more edges than any tree, and the optimiser chooses among them.

## 4. Flow-dependent network optimisation

The design is a spanning tree of the candidate graph. Flows follow from the tree (every
emitter's supply travels along its unique path to the sink), diameters from the flows and
costs from the diameters. Because cost grows less than proportionally with flow (economies
of scale), merging flows early is rewarded and the problem is a concave minimum-cost tree
problem: NP-hard in general, with many local optima. The optimiser is a local search
([optimisation.md](optimisation.md)):

- **initial tree**: minimum spanning tree by straight-line distance between the edge's end
  nodes (or routed length, routing weight, unit weights); this only selects the starting
  point, the objective always uses routed lengths;
- **Algorithm A**: exchange one tree edge for one non-tree edge on its fundamental cycle;
  steepest descent until no exchange improves;
- **Algorithm B**: insert a short path of up to *r* candidate edges between tree nodes and
  remove edges from the cycles it closes, evaluating the resulting spanning trees; after
  each accepted B move, Algorithm A resumes;
- **multi-start A**: Algorithm A from initial trees built with randomly perturbed weights.

All moves are evaluated incrementally and exactly; the incremental cost agrees with full
recomputation to rounding precision (tested on every reported result).

## 5. Cost model

Annual quantity *q* (t/yr) → mass flow ṁ = *q* / 31 536 000 s → inner diameter
*D* = √(4ṁ / (πρv)) with ρ = 900 kg/m³ and *v* = 3 m/s → cost per km
*p* (*a D²* + *b D* + *c*) with *a* = 996 820, *b* = 441 912, *c* = 223 522 EUR/km (2010)
and *p* = 1.36. Edges without flow cost nothing.

This is the default model. The optimiser accepts any other edge-additive cost of flow,
length and edge attributes ([cost_models.md](cost_models.md)). The figures and results
in this documentation use the default model.

## 6. Quantities that must not be confused

| Quantity | Unit | Meaning | Used for |
|---|---|---|---|
| **Routing weight** | multiplier × m | Sum of cell multipliers × step lengths along a path | Choosing least-cost paths. Not money: it ranks corridors. |
| **Physical length** | m | Geometric length of the routed cell sequence | Input to the cost model; built length |
| **Construction cost** (objective) | EUR | Σ over built edges of length × *p*(*aD²* + *bD* + *c*) | The optimisation objective; network investment |
| **Marginal capacity cost** | EUR per t/yr | Cost saved when one emitter's supply is removed from the fixed tree, divided by its supply | Comparing the cost an emitter adds to a given design; not a levelised cost per tonne and not a re-optimised value |
| **Heuristic quality** | % | Gap of a tree's objective to the best objective found by any search | Comparing search strategies; not a gap to a proven optimum |

The surface multipliers influence the objective only through the routes they select. A
cost surface that attracts routes into existing corridors (multiplier < 1) can make paths
physically longer, so the routing weight and the engineering cost of a network can move in
opposite directions (see [geographical_sensitivity.md](geographical_sensitivity.md)).

## 7. Regional pre-assignment for several sinks

`assign_emitters_to_sinks` pre-assigns emitters to sinks by Euclidean distance with a
capacity-dependent rule, before any routing; each region is then routed and optimised
independently (figure 12). This is an approximate heuristic: the assignment ignores routed
costs and the regions cannot share trunk lines. The combined result is not a multi-sink
optimum, and no global optimality is claimed.

## 8. Assumptions and limitations

- One sink per optimised network; tree topology (no loops, no redundancy).
- Continuous diameters; no pressure-drop, booster, compression or operating costs.
- Costs are investment costs of the pipelines only, at the stated price basis.
- Routing on a 600 m (or user-chosen) raster: features narrower than a cell act through
  the all-touched rasterisation rule; route geometry is cell-centre to cell-centre.
- Candidate graph: routes exist only between each terminal's *k* nearest neighbours; a
  better route outside this set cannot be selected.
- The optimisation heuristics return local optima. No result is claimed to be globally
  optimal; a search stopped by a budget is reported as not converged.
- Multipliers and cost coefficients are model inputs taken from the literature, not cost
  estimates for a specific project.
- Route alignments on the raster are one of many near-equivalent alignments; they indicate
  corridors, not planned routes.

## Reference

Yeates, C., Abdelshafy, A., Schmidt-Hattenberger, C., Walther, G. (2024). Industrial CO₂
transport in Germany: Comparison of pipeline routing scenarios. *International Journal of
Greenhouse Gas Control* 137, 104225. https://doi.org/10.1016/j.ijggc.2024.104225
