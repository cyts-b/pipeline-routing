# German demonstration

`case_studies/germany/` applies the package to German cement and lime installations. It
is a national-scale, illustrative demonstration of the software with stated inputs and
settings, not a planning study. It is a new case study, not a reproduction of the results
of Yeates et al. (2024), whose inputs, emitter set and settings differ.

## Data

The packaged data (8 MB, `case_studies/germany/data/`, sources and attribution in its
`README.md`) are on one grid: EPSG:31468, 600 m, 1072 × 1453 cells, 1.0 million valid
cells.

- **Cost surface** (`surface.toml`, figures 1–2): population class squared (Zensus 2011);
  multipliers for existing gas pipelines ≥ 350 mm (0.25), major roads and railways (3),
  rivers and lakes (10), protected areas (10) and national parks (30); slope factor 1–20
  from EU-DEM. Overlapping multipliers multiply.
- **Emitters**: 81 installations from the German emissions trading registry with mean
  verified emissions 2015–2017: 36 cement clinker installations (19.65 Mt CO₂/yr) and 45
  lime installations (8.81 Mt CO₂/yr), 28.46 Mt CO₂/yr in total. 38 are located at validated
  plant sites and 43 (most lime installations) at postcode centroids; the latter locate an
  installation only approximately.
- **Installations and supply nodes**: installations with identical coordinates (several
  installations on one plant site, or several in one postcode area) become one terminal and
  one supply node with their summed supply. The 36 clinker installations occupy 32 distinct
  locations, the 81 cement and lime installations 68. Each installation keeps its
  identity in the outputs (`terminals` layer, marginal costs per installation).
- **Destinations**: three gas-network nodes used as hypothetical transport end points:
  Dornum (North Sea landfall), Zevenaar/Elten (Dutch border) and Lubmin (Baltic coast). No
  CO₂ export, injection or storage capacity is implied.

## Scenarios

| File | Installations | Destination |
|---|---|---|
| `clinker_{dornum,zevenaar_elten,lubmin}.toml` | 36 clinker | one each |
| `cement_lime_{dornum,zevenaar_elten,lubmin}.toml` | 81 clinker and lime | one each |
| `cement_lime_regional.toml` | 81 | regional pre-assignment to all three |
| `reference_raster_clinker_dornum.toml` | 36 | Dornum, on the construction cost raster of the 2024 publication |
| `reference_raster_subset.toml` | 6 large clinker installations | Dornum (fast test case) |

All use the default cost model, routing and A+B optimisation (radius 3, Euclidean initial
tree).

```bash
uv run python case_studies/germany/run_case_study.py        # all scenarios, 3–4 min
uv run python case_studies/germany/compare_scenarios.py     # scenario_comparison.csv
uv run pipeline-routing run case_studies/germany/cement_lime_lubmin.toml \
    --out outputs/germany/cement_lime_lubmin --figures       # a single scenario
```

`uv run python reproduce.py` runs all of this, the custom cost model example and every
figure, and checks the results against `case_studies/reference_results.csv`. The figure
of the 2024 construction raster scenario is figure 13 of the
[gallery](figure_gallery.md#figure-13--two-cost-surfaces-compared).

## Results (default settings)

![Clinker networks](figures/fig05_clinker_networks.png)

![Cement and lime networks](figures/fig06_cement_lime_networks.png)

| Network | Supply nodes | Candidate nodes / edges | Built length | Investment | Per unit capacity | Max. diameter | A → A+B |
|---|---|---|---|---|---|---|---|
| 36 → Dornum | 32 | 180 / 247 | 2 788 km | 1.471 bn | 74.9 EUR per t/yr | 0.54 m | 0 |
| 36 → Zevenaar/Elten | 32 | 182 / 249 | 2 778 km | 1.412 bn | 71.9 | 0.54 m | 0 |
| 36 → Lubmin | 32 | 182 / 250 | 3 009 km | 1.636 bn | 83.3 | 0.54 m | −0.17 % |
| 81 → Dornum | 68 | 356 / 485 | 4 064 km | 2.064 bn | 72.5 | 0.65 m | −0.26 % |
| 81 → Zevenaar/Elten | 68 | 351 / 477 | 3 938 km | 1.962 bn | 69.0 | 0.65 m | −0.35 % |
| 81 → Lubmin | 68 | 352 / 479 | 4 129 km | 2.244 bn | 78.8 | 0.65 m | 0 |
| 36 → Dornum, publication raster | 32 | 197 / 274 | 2 698 km | 1.431 bn | 72.8 | 0.54 m | 0 |

Investment in EUR (2010 coefficients × 1.36), pipelines only; per unit capacity = investment
divided by the annual quantity transported. All searches converged; no terminal had to be
relocated. Runtime 11–18 s (36) and 23 s (81) per scenario, peak memory 0.56–0.61 GB.
"36 → Dornum" denotes the 36 clinker installations and "81" the 81 cement and lime
installations; the supply-node column counts distinct installation locations.

![Scenario comparison](figures/fig07_scenario_comparison.png)

**36 versus 81 installations.** Adding the 45 lime installations (+45 % emissions)
doubles the candidate graph and adds 37–46 % to the built length and 37–40 % to the
investment, while the investment per unit capacity falls by 3–5 %: the additional
emitters share trunk lines, and larger flows are cheaper per tonne. Zevenaar/Elten is the
cheapest destination and Lubmin the most expensive in both groups.

**Optimisation.** The default results are local optima. Searches with more computation
found cheaper networks on three of the six candidate graphs: 100 multi-start A starts
with the default settings were up to 0.9 % (36 installations) and 1.6 % (81) cheaper than
the default A+B result, and equal to it (within 0.001 %) on the other three (see [optimisation.md](optimisation.md)). Differences of this size on
one fixed candidate graph are genuine improvements of the same design problem, but they
are of the same order as the variation caused by geographical inputs
([geographical_sensitivity.md](geographical_sensitivity.md)).

**Marginal costs.** The fixed-topology marginal investment per installation (figure 10) ranges
from about 5 to 800 EUR per t/yr; the median is 22–34 EUR per t/yr. It is reported per
installation; installations sharing a supply node have the same value. Small, remote
installations at the ends of long branches have the highest values. These are
investment-based indicators for the given tree, not levelised transport costs and not
re-optimised values.

![Marginal costs](figures/fig10_marginal_costs.png)

**Reference raster.** On the construction cost raster of the 2024 publication, the
36-installation network to Dornum costs 1.431 bn EUR (2 698 km), 2.7 % less than on the
cost surface rebuilt from the packaged layers. The two surfaces differ in their inputs and
preprocessing.

## Regional pre-assignment to three destinations

![Regional clustering](figures/fig12_regional_clustering.png)

The regional variant first pre-assigns every installation to one destination by a
capacity-dependent Euclidean rule, then routes and optimises each region independently.
The pre-assignment sends 14 installations (3.6 Mt/yr) to
Dornum, 55 (21.0 Mt/yr) to Zevenaar/Elten and 12 (3.9 Mt/yr) to Lubmin. The three regional
networks together cost 1.948 bn EUR (4 073 km), 0.7 % less than the best single-destination
network (Zevenaar/Elten, 1.962 bn EUR). The regional total is an approximation: the
assignment ignores routed costs and the regions cannot share trunk lines, so it is not a
multi-sink optimum and no global optimality is claimed. A difference of this size is
comparable to the variation observed under tie resolution alone and should not be read as
a robust advantage of the regional layout.

## Sensitivity

The sensitivity of these results to the geographic inputs and routing settings is
reported in [geographical_sensitivity.md](geographical_sensitivity.md). In those
experiments, network cost changed by up to about 1 % under the tie resolution of
equal-cost routes alone (an empirical observation, not a statistical bound); route
alignments varied much more and should be read as indicative corridors.
