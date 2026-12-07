# Performance

Measurements on a laptop-class Linux machine (16 logical cores, 16 GB RAM, Python 3.12);
every workflow runs in a single process. Runtimes vary with hardware and load; evaluation
counts do not.

## End-to-end runs (German demonstration, 600 m grid, 1.0 million valid cells)

| Step | 36 installations | 81 installations |
|---|---|---|
| Cost surface from packaged layers | ≈ 1 s | ≈ 1 s |
| Raster graph (8-neighbour, ≈ 4 million edges) | 0.2 s | 0.2 s |
| Least-cost paths and candidate graph | 10 s (271 pairs) | 21 s (≈ 600 pairs) |
| Optimisation, A+B radius 3 (default Euclidean initial tree) | 4–7 s | 0.7–1.1 s |
| Peak memory (whole process) | 0.56–0.59 GB | 0.59 GB |

All eight scenarios of `run_case_study.py` take about 3–4 minutes together. The regional
scenario (81 installations, three destinations) takes 23 s because the raster graph is
built once and shared by the regions. Data preparation from the original downloads
(`prepare_data.py`, not needed to use the packaged data) takes about 1 minute and 1.6 GB.

## Optimisation effort

Objective evaluations are counted per stage and reported in `summary.json`. On the German
candidate graphs (180 nodes / 250 edges and 350 nodes / 480 edges):

| Search | Evaluations | Time |
|---|---|---|
| Algorithm A (routed-length initial tree) | 7 × 10³ – 5 × 10⁴ | 0.05–0.6 s |
| Algorithm B, radius 3 | 8 × 10³ – 5 × 10⁴ | 0.3–2.5 s |
| Algorithm B, radius 4 | 4 × 10⁴ – 5 × 10⁵ | 1.6–39 s |
| Algorithm B, radius 5 (to convergence) | 4 × 10⁵ – 3 × 10⁶ | 23–286 s |
| One multi-start A start | 7 × 10³ – 5 × 10⁴ | 0.08 s (36) / 0.6 s (81) |

The number of spanning trees that B enumerates per inserted path grows steeply with the
radius and with graph density (figure 9); `b_max_trees_per_path` bounds it, and the time
and evaluation budgets bound the stage. Memory of the optimiser is small (≈ 120 MB process
size); the memory peak of a run comes from the raster graph and the least-cost searches.

## User-defined cost models

A+B with default settings on four German candidate graphs, best of three runs:

| Network | Built-in model | Function reproducing the built-in cost | Power law, exponent 0.6 |
|---|---|---|---|
| 36 → Dornum | 4.1 s | 4.9 s (×1.2) | 0.25 s |
| 36 → Lubmin | 7.4 s | 9.2 s (×1.2) | 0.19 s |
| 81 → Dornum | 0.66 s | 1.7 s (×2.6) | 1.4 s |
| 81 → Lubmin | 1.2 s | 2.9 s (×2.5) | 1.9 s |

The function model follows exactly the same search as the built-in model, with the same
evaluations and the same result. The extra time is the Python call per edge cost. A
different model leads to a different search, so its run time differs (power-law column).
Support for user-defined models does not change the run time of the built-in model.

## Scaling with the raster

The raster graph has about 8 edges per valid cell. Least-cost routing runs one Dijkstra
search per terminal over the whole graph (`max_simultaneous_sources = 1` keeps one
distance array in memory). Runtime therefore grows roughly with the number of terminals ×
the number of valid cells; memory with the number of valid cells. A coarser grid reduces
both quadratically with the cell size.

## Reproducibility

Results with evaluation budgets are bit-for-bit reproducible. With time budgets, a search
that reaches its time limit may stop at a different point on a slower or busier machine;
the stop reason is reported, and a converged search does not depend on the time limit.
Multi-start runs are reproducible for a given seed; the first *n* starts of a longer run
are identical to an *n*-start run.
