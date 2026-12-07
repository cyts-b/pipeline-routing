# Geographical sensitivity

How much do the designed networks depend on the geographic inputs and on the routing
settings? One-at-a-time variants of the default German surface and routing configuration
were routed and optimised with the A+B search (radius 3, routed-length initial tree, the
configuration at the time of the experiment) for two networks to Dornum: 36 cement clinker
installations and 81 cement and lime installations. Each variant is compared
with the reference on four levels:

1. **cost surface**: share of cells whose multiplier changes;
2. **routes**: share of least-cost paths between common terminal pairs that are
   cell-identical, and mean change of their routing weight and length;
3. **candidate graph**: size and cell overlap;
4. **optimised network**: engineering cost (the objective), built length, and route overlap
   (Jaccard index of the raster cells of the built networks).

Results: `case_studies/germany/results/geographical_sensitivity.csv`; figure 11.

![Geographical sensitivity](figures/fig11_geographical_sensitivity.png)

## The tie-resolution baseline

Least-cost paths on a raster are often not unique: many cells share a multiplier, so
paths of equal (or nearly equal) routing weight run side by side. Multiplying the surface
by 1 + 10⁻⁹·*U* with three random seeds changes no cost class and no path weight, yet only
4–5 % of the least-cost paths stay cell-identical, the built networks share 76–83 % of
their cells, and the optimised cost changes by −0.1 to +0.9 % (built length −0.1 to +0.8 %).
The optimiser is a local search, and slightly different candidate graphs lead it to
different local optima.

This baseline is an empirical observation from three perturbations of two networks, not a
statistical threshold or a confidence interval. It describes how much a single routing and
optimisation run can vary for reasons unrelated to the input being changed. Accordingly,
cost or length differences of up to about 1 %, or route overlaps above about 0.8, between
two **geographical input variants** cannot be attributed to the input change on the basis
of one run each. The statements below describe effects that exceed this observed variation.

This applies to comparisons across changed inputs and therefore changed candidate graphs.
It does not apply to different optimisation strategies on one **identical** candidate
graph: there, a lower objective is a genuine improvement of the same design problem,
however small ([optimisation.md](optimisation.md)).

## Protected-area geometry

The CDDA polygons were simplified with tolerances of 100, 300 and 1000 m before
rasterisation, and compared with the unsimplified polygons:

| Tolerance | Vertices | GeoPackage | Cells with changed multiplier | Paths identical (36 / 81) | Cost change (36 / 81) | Route overlap (36 / 81) |
|---|---|---|---|---|---|---|
| none (reference) | 14.7 M | 243 MB | — | 100 % | — | 1 |
| 100 m | 1.1 M | 26 MB | 0.49 % | 12 % / 25 % | −0.24 % / −0.13 % | 0.62 / 0.75 |
| 300 m | 0.75 M | 19 MB | 1.65 % | 2 % / 6 % | −0.38 % / +0.09 % | 0.56 / 0.59 |
| 1000 m | 0.62 M | 17 MB | 4.66 % | 1 % / 3 % | +0.17 % / +0.52 % | 0.46 / 0.48 |

Simplification changes the cost of the optimised networks by less than the tie
baseline, but it moves routes: at 300 m and above the route overlap falls clearly below
the baseline. The packaged data therefore contain neither simplified nor full polygons, but
masks rasterised from the unsimplified polygons onto the 600 m grid (all touched cells).
These masks are exact at the modelling resolution and take 99 kB instead of 243 MB. Users
with a different grid can rasterise the original data with `prepare_data.py`.

## Cost-surface parameters

| Variant (default) | Cost change 36 / 81 | Length change 36 / 81 | Route overlap 36 / 81 |
|---|---|---|---|
| Protected-area multiplier 5 (10) | −2.4 % / +0.5 % | −2.8 % / +0.2 % | 0.35 / 0.45 |
| Protected-area multiplier 20 (10) | +6.2 % / +3.8 % | +8.4 % / +6.1 % | 0.46 / 0.51 |
| Pipeline-corridor multiplier 0.5 (0.25) | +0.4 % / −1.2 % | +3.4 % / −1.1 % | 0.25 / 0.44 |
| Pipeline-corridor multiplier 1, no corridor effect (0.25) | −2.1 % / −3.3 % | +1.0 % / −5.5 % | 0.14 / 0.17 |
| Pipelines DN > 350 mm (≥ 350 mm) | −1.0 % / −0.8 % | −0.1 % / −0.5 % | 0.71 / 0.83 |
| Pipelines DN ≥ 600 mm | −1.4 % / 0.0 % | −0.7 % / +0.2 % | 0.63 / 0.56 |
| Pipelines, all diameters | +2.6 % / +2.0 % | +3.7 % / +1.6 % | 0.56 / 0.64 |
| Slope: fixed angle classes (relative DN) | +1.1 % / +0.7 % | +4.2 % / +1.8 % | 0.40 / 0.51 |
| Slope: relative DN on a fixed 0–250 range (observed range) | −1.3 % / +0.5 % | −1.6 % / +0.4 % | 0.52 / 0.75 |

- **Protected areas** are the strongest cost lever: they cover 45 % of the domain, so a
  higher multiplier forces long detours (+6 % cost at ×20 for 36 installations).
- **Existing pipeline corridors**: with the default multiplier of 0.25 the routes follow
  corridors. Removing the corridor discount (multiplier 1) *lowers* the engineering cost
  by 2–3 % and changes most routes. The routing weight rewards corridor use, but the cost
  model knows nothing about corridors: corridor routes can be longer. The corridor
  multiplier expresses a preference (permitting, existing rights of way) that the
  engineering cost does not capture, which is why routing weight and construction cost
  must be read separately.
- **Pipeline diameter threshold**: including all diameters adds many small-diameter
  corridors and raises the cost by 2–3 %; thresholds of 350–600 mm stay close to the
  reference.
- **Slope transformation**: both alternatives change a third of the cells and most routes,
  but the cost by only about 1 %.

## Routing and candidate-graph settings

| Variant (default) | Candidate edges 36 / 81 | Cost change 36 / 81 | Route overlap 36 / 81 | Time 36 / 81 |
|---|---|---|---|---|
| Reference | 247 / 485 | — | 1 / 1 | 18 s / 40 s |
| *k* = 7 (14) | 173 / 352 | −0.7 % / +1.1 % | 0.59 / 0.81 | 17 s / 32 s |
| *k* = 10 | 216 / 427 | −0.2 % / −0.5 % | 0.78 / 0.97 | 16 s / 38 s |
| *k* = 20 | 290 / 550 | +0.2 % / −0.4 % | 0.66 / 0.73 | 16 s / 49 s |
| Cycle pruning off | 1315 / 2229 | −0.7 % / +1.9 % | 0.72 / 0.65 | 80 s / 113 s |
| Pruning area limit 100 km² (50 km²) | 230 / 421 | +0.1 % / +0.9 % | 0.99 / 0.93 | 17 s / 39 s |
| Pruned cycles of 3–8 nodes (3–6) | 247 / 482 | 0.0 % / +0.1 % | 1.00 / 0.99 | 17 s / 38 s |

The number of neighbours and the pruning rules change the candidate graph substantially,
but the cost of the optimised network by amounts comparable to the tie-resolution baseline,
and not monotonically: a larger candidate graph does not reliably give a cheaper network, because
the heuristic search can end in a different local optimum. Without pruning the candidate
graph is about five times larger and the run 3–4.5 times slower, with no systematic
gain.

## Conclusions and recommendations

- In these experiments, network cost changed by about 2 % or less under the protected-area
  geometry, the routing settings and the slope transformation, comparable to the variation
  observed under tie resolution alone; route geometry changed considerably more. Reported
  route alignments are one of many near-equivalent alignments and should be read as
  indicative corridors, not as planned routes.
- The multipliers of protected areas and existing pipeline corridors, and the selection
  of pipelines that count as corridors, change both cost and routes beyond the baseline.
  They are scenario assumptions and should be reported and varied in applications.
- Protected areas are packaged as exact masks from the unsimplified polygons; no
  simplification is applied.
- The surface and routing defaults are unchanged: protected-area multiplier 10 (national parks 30),
  pipeline corridors 0.25 for DN ≥ 350 mm, relative-DN slope, *k* = 14, pruning of 3–6-node
  cycles below 50 km².
