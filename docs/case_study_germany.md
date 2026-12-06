# German demonstration

`case_studies/germany/` applies the package to German cement and lime installations. It
demonstrates the software with stated inputs and settings. It is not a reproduction of the
results of Yeates et al. (2024), whose inputs, emitter set and settings differ.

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
  plant sites and 43 (most lime installations) at postcode centroids.
- **Destinations**: three gas-network nodes used as hypothetical transport end points:
  Dornum (North Sea landfall), Zevenaar/Elten (Dutch border) and Lubmin (Baltic coast). No
  CO₂ export, injection or storage capacity is implied.

## Scenarios

| File | Emitters | Destination |
|---|---|---|
| `clinker_{dornum,zevenaar_elten,lubmin}.toml` | 36 clinker | one each |
| `cement_lime_{dornum,zevenaar_elten,lubmin}.toml` | 81 clinker and lime | one each |
| `cement_lime_regional.toml` | 81 | regional pre-assignment to all three |
| `reference_raster_clinker_dornum.toml` | 36 | Dornum, on the construction cost raster of the 2024 publication |
| `reference_raster_subset.toml` | 6 large clinker installations | Dornum (fast test case) |

All use the default cost model, routing and A+B optimisation (radius 3).

```bash
uv run python case_studies/germany/run_case_study.py        # all scenarios, ~3 min
uv run python case_studies/germany/compare_scenarios.py     # scenario_comparison.csv
uv run pipeline-routing run case_studies/germany/cement_lime_lubmin.toml \
    --out outputs/germany/cement_lime_lubmin --figures       # a single scenario
```

## Results (default settings)

![Clinker networks](figures/fig05_clinker_networks.png)

![Cement and lime networks](figures/fig06_cement_lime_networks.png)

| Network | Candidate nodes / edges | Built length | Investment | Per unit capacity | Max. diameter | A → A+B |
|---|---|---|---|---|---|---|
| 36 → Dornum | 180 / 247 | 2 808 km | 1.483 bn | 75.5 EUR per t/yr | 0.54 m | −0.02 % |
| 36 → Zevenaar/Elten | 182 / 249 | 2 776 km | 1.421 bn | 72.3 | 0.54 m | −0.03 % |
| 36 → Lubmin | 182 / 250 | 3 005 km | 1.645 bn | 83.7 | 0.54 m | −0.19 % |
| 81 → Dornum | 356 / 485 | 4 064 km | 2.065 bn | 72.6 | 0.65 m | −0.56 % |
| 81 → Zevenaar/Elten | 351 / 477 | 3 938 km | 1.962 bn | 69.0 | 0.65 m | −0.81 % |
| 81 → Lubmin | 352 / 479 | 4 067 km | 2.247 bn | 79.0 | 0.65 m | −0.28 % |
| 36 → Dornum, publication raster | 197 / 274 | 2 699 km | 1.430 bn | 72.8 | 0.54 m | 0 |

Investment in EUR (2010 coefficients × 1.36), pipelines only; per unit capacity = investment
divided by the annual quantity transported. All searches converged; no terminal had to be
relocated. Runtime 10 s (36) and 24 s (81) per scenario, peak memory 0.56 GB.

![Scenario comparison](figures/fig07_scenario_comparison.png)

**36 versus 81 installations.** Adding the 45 lime installations (+45 % emissions)
doubles the candidate graph and adds 35–45 % to the built length and 37–39 % to the
investment, while the investment per unit capacity falls by 4–6 %: the additional
emitters share trunk lines, and larger flows are cheaper per tonne. Zevenaar/Elten is the
cheapest destination and Lubmin the most expensive in both groups.

**Optimisation.** With more emitters the gains of Algorithm B grow (0.3–0.8 % at radius 3
for 81 installations, 0.02–0.2 % for 36). Better networks exist than the default A+B
result: multi-start A found networks up to 1.4 % (36 installations) and 2.0 % (81) cheaper
(see [optimisation.md](optimisation.md)). The default results are local optima.

**Marginal costs.** The fixed-topology marginal investment per emitter (figure 10) ranges
from about 5 to 800 EUR per t/yr; the median is 23–29 EUR per t/yr. Small, remote
installations at the ends of long branches have the highest values. These are
investment-based indicators for the given tree, not levelised transport costs and not
re-optimised values.

![Marginal costs](figures/fig10_marginal_costs.png)

**Reference raster.** On the construction cost raster of the 2024 publication, the
36-installation network to Dornum costs 1.430 bn EUR (2 699 km), 3.5 % less than on the
cost surface rebuilt from the packaged layers. The two surfaces differ in their inputs and
preprocessing.

## Regional pre-assignment to three destinations

![Regional clustering](figures/fig12_regional_clustering.png)

The capacity-dependent Euclidean pre-assignment sends 14 installations (3.6 Mt/yr) to
Dornum, 55 (21.0 Mt/yr) to Zevenaar/Elten and 12 (3.9 Mt/yr) to Lubmin. The three regional
networks together cost 1.950 bn EUR (4 103 km), 0.6 % less than the best single-destination
network (Zevenaar/Elten, 1.962 bn EUR). The regional total is an approximation: the
assignment ignores routed costs, and the regions cannot share trunk lines. It is not a
global multi-sink optimum.

## Sensitivity

The sensitivity of these results to the geographic inputs and routing settings is
reported in [geographical_sensitivity.md](geographical_sensitivity.md). Network cost
changes by about ±1 % with the tie resolution of equal-cost routes alone; route
alignments vary much more and should be read as corridors.
