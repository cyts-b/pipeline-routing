# German demonstration data

Prepared with `case_studies/germany/prepare_data.py`; processing steps, checksums and
feature counts are recorded in `preparation_log.json`. Routing grid: EPSG:31468, 600 m,
north-up, x 4 069 800–4 713 000 m, y 5 238 000–6 109 800 m (1072 × 1453 cells).

| File | Content | Source |
|---|---|---|
| `population_class_600m.tif` | Population class per cell (−1 unpopulated, 1–6), NoData outside the census coverage; centre-point rasterisation of the 1 km grid | Zensus 2011, population grid in classes, © Statistische Ämter des Bundes und der Länder |
| `slope_dn_600m.tif` | Slope digital numbers, slope = arccos(DN/250); DN 0 = NoData; nearest-neighbour resampling of the 25 m tiles E40N20 and E40N30 | EU-DEM v1.0 slope, Copernicus Land Monitoring Service (EEA). Produced using Copernicus data and information funded by the European Union – EU-DEM layers |
| `protected_areas_600m.tif` | Mask (1/0) of nationally designated protected areas other than national parks (567 476 cells) | EEA, Common Database on Designated Areas (CDDA) v15 |
| `national_parks_600m.tif` | Mask (1/0) of national parks (39 229 cells) | EEA, CDDA v15 |
| `layers.gpkg`, layer `pipelines` | Gas transmission pipelines with source attributes (`DIAMETER` in mm, `VIRTUAL`) | Kunz, F. et al. (2017): Electricity, heat, and gas sector data for modeling the German system, DIW Data Documentation 92; reference data set v1.0.0 |
| `layers.gpkg`, layers `ne_*` | Rivers, lake centre lines, lakes, roads, railways (1:10 m); `ne_countries`: country polygons used for map context only | Natural Earth (public domain), naturalearthdata.com |
| `layers.gpkg`, layer `transitional_waters` | WFD transitional water bodies | EEA, WISE Water Framework Directive database |
| `construction_raster_reference.tif` | Construction cost raster of Yeates et al. (2024), unchanged values and georeferencing (axes flipped: pixel size −600, +600), lossless recompression | Yeates et al. (2024) |
| `emitters_cement_lime.csv` | 81 installations (36 cement clinker, 19.65 Mt CO₂/yr; 45 lime, 8.81 Mt CO₂/yr; total 28.46 Mt CO₂/yr), mean verified emissions 2015–2017, installation identifiers, `activity`, coordinates and `location_basis`: validated plant sites (34 clinker, 4 lime) or postcode centroids (2 clinker, 41 lime) | Emissions: German Emissions Trading Authority (DEHSt), installation lists; plant sites: compiled cement plant locations; centroids: GeoNames postcodes |
| `sinks.csv` | Gas-network nodes used as hypothetical CO₂ destinations (Dornum, Zevenaar/Elten, Lubmin, and two further coastal nodes) | Kunz et al. (2017) node data set |

The protected-area masks are rasterised from the full-detail CDDA polygons (geometry
repaired with `make_valid`, no simplification) with all touched cells, directly onto the
routing grid. At the 600 m modelling resolution they are therefore identical to rasterising
the original polygons; the polygons themselves are not stored. Vector layers are clipped to
the grid extent plus a 20 km margin and keep the source coordinate reference systems and
attributes.

The scenario files select installation groups with `query`: the 36 clinker installations
(`activity == "Production of cement clinker"`) or all 81 cement and lime installations.
Locations given as postcode centroids are approximate (most lime installations).
Destinations are hypothetical transport end points; no CO₂ export, injection or storage
capacity is implied.
