# Network optimisation

## Problem

Given a connected candidate graph with emitter supplies and one sink, find the spanning tree
whose construction cost Σ length · *p*(*aD²* + *bD* + *c*) is minimal, where every edge's
diameter *D* follows from the flow it carries. Because cost grows sub-linearly with flow,
this is a concave minimum-cost network design problem: NP-hard, with many local optima. The
package uses local search; the results are local optima, and no result is claimed to be
globally optimal.

The pipeline cost is the default. Every algorithm below works with any user-defined
edge-additive cost of flow, length and edge attributes ([cost_models.md](cost_models.md)).

## Algorithms

**Initial tree.** Minimum spanning tree under one of four edge weights (`initial_tree`):
straight-line (Euclidean) distance between the edge's end nodes (default), routed length,
routing weight, or unit weights. The weight only selects the starting tree: the objective is
always evaluated with routed lengths, and Algorithm B's inserted paths use `b_path_weight`
(routed length by default). The Euclidean distance comes from an edge attribute `euclidean`
or from node coordinates `x`/`y`. For a graph with neither, the routed length is used for
the initial tree instead and a warning is issued; the weight actually used is reported as
`initial_tree_weight` in the result summary.

**Algorithm A (edge exchange).** For every non-tree edge, adding it closes one fundamental
cycle; removing any other cycle edge gives a neighbouring tree. A evaluates all such
exchanges and applies the best (steepest descent) until none improves the cost by more than
`relative_tolerance` × cost. Each exchange is evaluated incrementally: only the flows on the
cycle change.

**Algorithm B (path insertion).** For each tree node, B inserts the shortest candidate path
(by `b_path_weight`) of at most `b_radius` edges to each target node (all nodes or supply
nodes only), which closes up to `b_radius` cycles at once, and evaluates the spanning trees
obtained by removing one edge from each closed cycle. An improving tree is accepted and
Algorithm A resumes from it; B is repeated until no insertion improves. B therefore reaches
trees that need several simultaneous exchanges, which A cannot reach because each single
exchange on the way is worse. Neighbourhood rules:

- `fixed`: radius `b_radius` (default 3);
- `growing`: per source node, the radius grows from 1 until at least `b_min_targets` supply
  nodes are within reach, but not beyond `b_max_radius`.

**Multi-start A.** Start 0 is the unperturbed initial tree; start *s* builds the initial
tree from the initial-tree weights multiplied by factors drawn uniformly from
[1 − *p*, 1 + *p*] (`multistart_perturbation`, default *p* = 0.5; random generator seeded
by `seed`) and runs A from it. The best local optimum is returned, so the result is never
worse than the unperturbed start. The first *n* starts of a longer run are identical to an
*n*-start run with the same seed.

**Budgets.** Each stage has a time limit and an evaluation limit, and B has a cap on the
trees evaluated per inserted path (`b_max_trees_per_path`). Defaults: A 600 s / 5 × 10⁷;
B 60 s / 3 × 10⁶ / 2 × 10⁵ per path; multi-start 60 s. Every result reports, per stage,
`converged` or the limit that stopped it (`time_limit`, `evaluation_limit`, or
`no_improvement_enumeration_truncated` when a capped enumeration found nothing). A search
stopped by a limit is reported as not converged; its result is still a valid tree, the best
one found.

**Exactness.** Incremental costs agree with full recomputation (`evaluate_network`) to
better than 10⁻¹² relative in every benchmark run below; every final tree was checked to be
a spanning tree of the candidate graph with conserved flows and zero cost on zero-flow
edges.

## Benchmarks on the German networks

Six networks: 36 cement clinker installations at 32 distinct locations (32 supply nodes;
180–182 candidate nodes, ≈ 250 candidate edges) and 81 cement and lime installations at 68
distinct locations (68 supply nodes; 351–356 candidate nodes, ≈ 480 edges), each to Dornum,
Zevenaar/Elten and Lubmin. Installations that share a location (the same plant site or the
same postcode centroid) are merged into one supply node; their individual identities and
supplies are kept in the outputs. Each configuration ran in a fresh process; times are
single-core. Full tables: `case_studies/germany/results/optimisation_benchmarks.csv`,
`multistart_summary.csv`, `multistart_variants.csv`, `equal_budget.csv`,
`hybrid_summary.csv`, `default_validation.csv`.

The benchmarks in the following subsections were run with a routed-length initial tree and,
for multi-start, *p* = 0.3 (column `initial_tree` in the tables). These were the defaults
at the time; the comparison that led to the current defaults is summarised under
[Current defaults](#current-defaults). The results come from six networks of one case study
and should not be generalised beyond graphs of this kind.

### Algorithm B neighbourhood

Improvement over A (both from the routed-length initial tree), default B budget unless
marked:

| Network | r2 | r3 (default) | r4 | r5 | grow 3→6 | r5, 900 s | r6, 900 s |
|---|---|---|---|---|---|---|---|
| 36 → Dornum | 0 | 0.02 % | 0.02 % | 0.58 % (25 s) | 0.58 % | — | 0.58 % |
| 36 → Zevenaar/Elten | 0 | 0.03 % | 0.03 % | 0.64 % (23 s) | 0.64 % | — | 0.64 % |
| 36 → Lubmin | 0 | 0.19 % | 0.72 % (28 s) | 0.70 %* | 0.58 %* | 1.22 % (122 s) | 1.22 % (277 s) |
| 81 → Dornum | 0.24 % | 0.56 % | 0.56 % | 0.55 %* | 0.24 %* | 0.56 % (286 s) | — |
| 81 → Zevenaar/Elten | 0.57 % | 0.81 % | 0.81 % | 0.72 %* | 0.72 %* | 0.81 % (127 s) | — |
| 81 → Lubmin | 0 | 0.28 % | 0.28 % | 0.28 %† | 0.13 %* | 0.28 % (142 s) | — |

\* stopped by the 60 s time limit (not converged). † enumeration capped, no improvement
found. All other entries converged. — not run. Radius 5 with 900 s was not run on 36 → Dornum
and 36 → Zevenaar/Elten; radius 5 had already converged there within the default budget,
and a longer budget cannot change a converged search. Radius 6 with 900 s was not run on
the 81-installation networks; the reason is not recorded (radius 5 with 900 s converged to
the radius-3 result there).

- At radius 3, B improved the A result on all six networks (0.02–0.81 %) in 0.3–2.5 s.
- Larger neighbourhoods paid off on the 36-installation networks: radius 5 converged within
  25 s with 0.6 % on two of them, and with a 900 s budget radius 5 reached 1.22 % on
  Lubmin. On the 81-installation networks radii 4–6 converged to the radius-3 result.
- Under the default 60 s budget, radius 5 and the growing rule could not finish on the
  denser networks; a time-limited larger neighbourhood can end **worse** than radius 3,
  because the moves applied before the limit differ.
- Supply-node targets only (`b_targets = "supply"`) are cheaper but found less (0–0.66 %).
- B's enumeration grows steeply with radius and with graph density (figure 9). On
  synthetic graphs (148 instances, 15–540 nodes) B at radius 3 improved A in about one
  instance in six, by up to 4.4 %; on the German networks it improved every instance.

### Initial tree

| Start | 36 → Dornum | 36 → Z/E | 36 → Lubmin | 81 → Dornum | 81 → Z/E | 81 → Lubmin |
|---|---|---|---|---|---|---|
| Routed length, A | 1.4829 | 1.4212 | 1.6479 | 2.0770 | 1.9784 | 2.2533 |
| Euclidean (current default), A | **1.4707** | **1.4122** | 1.6393 | 2.0689 | 1.9692 | 2.2439 |
| Routing weight, A | 1.4714 | 1.4129 | 1.6417 | 2.0780 | 1.9808 | 2.2217 |
| Unit weights, A | 1.5288 | 1.5223 | 1.8534 | 2.1629 | 2.0891 | 2.4998 |
| Routed length, A+B r3 | 1.4826 | 1.4208 | 1.6448 | 2.0654 | **1.9624** | 2.2469 |
| Euclidean (current default), A+B r3 | **1.4707** | **1.4122** | **1.6365** | **2.0636** | **1.9624** | 2.2439 |
| Routing weight, A+B r3 | 1.4714 | 1.4129 | 1.6369 | 2.0670 | 1.9808 | **2.2114** |

Objective in bn EUR. The Euclidean-length start gave the best A+B result on five of six
networks. The choice of start changed the result by more than B at radius 3 did. Unit
weights give the worst A result; B gains most from them (2–11 %), and on one network
(81 → Lubmin, 2.2283) unit-weight A+B beats the Euclidean start.

### Multi-start A

| Network | 10 starts | 100 starts | 1000 starts | Time per start | Distinct built networks in 1000 |
|---|---|---|---|---|---|
| 36 → Dornum | −0.80 % | −1.06 % | −1.12 % | 0.08 s | 129 |
| 36 → Zevenaar/Elten | −0.61 % | −0.61 % | −0.61 % | 0.09 s | 42 |
| 36 → Lubmin | −1.03 % | −1.39 % | −1.39 % | 0.08 s | 157 |
| 81 → Dornum | −0.07 % | −0.07 % | −0.09 % | 0.6 s | 200 |
| 81 → Zevenaar/Elten | +0.09 % | 0.00 % | 0.00 % | 0.6 s | 233 |
| 81 → Lubmin | −1.49 % | −1.67 % | −1.91 % | 0.55 s | 417 |

Change relative to A+B radius 3 (negative = cheaper); routed-length starts, *p* = 0.3.
Three counts are distinguished: every start ended in a different **complete spanning tree**
(1000 of 1000), because the routing of zero-flow branches varies at no cost; the number of
different **built networks** (the sets of edges that carry flow) is much smaller (last
column); and the number of different **objective values** equals the number of built
networks in every run recorded here (`multistart_summary.csv`, `multistart_variants.csv`).
With 200 starts, *p* = 0.5 matched or beat *p* = 0.3 on every network and Euclidean-weight
starts on five of six; *p* = 0.1 was weaker (too little diversification). The cheapest
network for 81 → Lubmin (2.2022 bn EUR, 2.0 % below A+B) came from 200 starts at *p* = 0.5
and from Euclidean starts.

### Hybrid (multi-start, then B on the best distinct optima)

Algorithm B (radius 3, 900 s budget) was applied to the 5 or 20 best distinct optima of the
first 10, 100 and 1000 starts (211 runs, 209 converged, 2 stopped by the time limit).

- B improved two thirds of the optima it was given (144 of 211), but never improved the best optimum of a
  pool of 1000 starts.
- From small pools on the 81-installation networks, B on the best five optima improved the
  pool's best by up to 0.29 % for 5–11 s extra. For 81 → Lubmin, 10 starts plus B (≈ 15 s)
  found a network that multi-start alone did not reach within 250 starts (120 s).
- On the 36-installation networks the hybrid never beat its own pool's best.
- At equal budgets on the larger networks the hybrid can be the best strategy: with 60 s
  for 81 → Lubmin it found the cheapest network of all strategies (table below).

### Equal budgets

Best objective within a sequential time budget (bn EUR; full table in `equal_budget.csv`).
— means that no run of that strategy finished within the budget, so there is no result
(for example, radius 4 took 28 s on 36 → Lubmin; the hybrid needs its multi-start pool and
the B refinements to finish). Bold: best in the row.

| Budget | Network | A | A+B r3 | best A+B, larger radius | Multi-start A | Hybrid |
|---|---|---|---|---|---|---|
| 5 s | 36 → Lubmin | 1.6479 | 1.6448 | — | **1.6219** | — |
| 60 s | 36 → Lubmin | 1.6479 | 1.6448 | 1.6361 (r4) | **1.6219** | 1.6278 |
| 5 s | 81 → Lubmin | 2.2533 | 2.2469 | — | **2.2135** | — |
| 60 s | 81 → Lubmin | 2.2533 | 2.2469 | 2.2469 (r4, r5) | 2.2095 | **2.2040** |
| 10 s | 81 → Z/E | 1.97838 | **1.96236** | — | 1.96237 | — |

![Convergence](figures/fig08_convergence.png)

## Choosing a strategy

The findings below come from the six German networks and the synthetic graphs. They are
not a general guarantee.

- **A alone** is enough for a first design or screening: it costs well under a second here,
  and its result was within 0.6–2.3 % of the best found.
- **A+B at radius 3** (the default) is cheap and improved A on every German network. Keep
  it on.
- **Larger B neighbourhoods** (radius 4–6, or the growing rule) pay off on sparse candidate
  graphs with a few emitters when they are given enough budget to converge (here 30–300 s);
  check the stop reason, because a time-limited larger neighbourhood can be worse than
  radius 3.
- **Multi-start A** found cheaper networks than A+B at radius 3 on five of the six
  networks within 100 starts (by 0.07–1.67 %; equal on the sixth) (≈ 10 s for 36 installations, ≈ 1 min for 81), and reached
  within 0.35 % of the best found on all six. On two of the 81-installation networks it
  gained less than 0.1 % over A+B, and at equal budgets on the larger networks the hybrid
  below did better. Multi-start A is therefore a good use of additional computation here,
  not a replacement for B in general.
- **Multi-start followed by B** adds little after many starts, but is a cheap complement to
  a small number of starts on denser graphs.
- **Euclidean initial trees** (the default) were better than routed-length trees on five of
  six networks.
- Small differences between strategies on one fixed candidate graph are genuine differences
  in the objective, even when they are smaller than the variation caused by geographical
  inputs ([geographical_sensitivity.md](geographical_sensitivity.md)).

## Current defaults

The defaults `initial_tree = "euclidean"` and `multistart_perturbation = 0.5` were adopted
after the benchmarks above. Both together were checked against the previous configuration
(routed-length start, *p* = 0.3) on the six networks (`default_validation.csv`, bn EUR):

| Network | A+B, previous | A+B, current | 10 starts, previous | 10 starts, current | 100 starts, previous | 100 starts, current |
|---|---|---|---|---|---|---|
| 36 → Dornum | 1.48257 | 1.47070 | 1.47070 | 1.47070 | 1.46687 | 1.46595 |
| 36 → Zevenaar/Elten | 1.42083 | 1.41216 | 1.41216 | 1.41216 | 1.41216 | 1.41216 |
| 36 → Lubmin | 1.64479 | 1.63650 | 1.62783 | 1.62386 | 1.62189 | 1.62189 |
| 81 → Dornum | 2.06538 | 2.06357 | 2.06384 | 2.06357 | 2.06384 | 2.06357 |
| 81 → Zevenaar/Elten | 1.96236 | 1.96236 | 1.96418 | 1.96237 | 1.96237 | 1.96236 |
| 81 → Lubmin | 2.24694 | 2.24391 | 2.21349 | 2.21260 | 2.20950 | 2.20769 |

The current defaults gave an equal or lower objective in all 36 comparisons (A+B by up to
0.8 %, multi-start by up to 0.2 %); all trees were verified by full recomputation. The
historical benchmark tables above keep their original configuration.
