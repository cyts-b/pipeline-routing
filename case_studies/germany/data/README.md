# German demonstration data

Prepared with `case_studies/germany/prepare_data.py`; processing steps, checksums and
feature counts are recorded in `preparation_log.json`. Routing grid: EPSG:31468, 600 m,
north-up, x 4 069 800–4 713 000 m, y 5 238 000–6 109 800 m (1072 × 1453 cells).

| File | Content | Source |
|---|---|---|
| `population_class_600m.tif` | Population class per cell (−1 unpopulated, 1–6), NoData outside the census coverage; centre-point rasterisation of the 1 km grid | Zensus 2011, population grid in classes, © Statistische Ämter des Bundes und der Länder |
| `slope_dn_600m.tif` | Slope digital numbers, slope = arccos(DN/250); DN 0 = NoData; nearest-neighbour resampling of the 25 m tiles E40N20 and E40N30 | EU-DEM v1.0 slope, Copernicus Land Monitoring Service (EEA). Produced using Copernicus data and information funded by the European Union – EU-DEM layers |
| `layers.gpkg`, layer `pipelines` | Gas transmission pipelines with source attributes (`DIAMETER` in mm, `VIRTUAL`) | Kunz, F. et al. (2017): Electricity, heat, and gas sector data for modeling the German system, DIW Data Documentation 92; reference data set v1.0.0 |
| `layers.gpkg`, layers `ne_*` | Rivers, lake centre lines, lakes, roads, railways (1:10 m) | Natural Earth (public domain), naturalearthdata.com |
| `layers.gpkg`, layer `transitional_waters` | WFD transitional water bodies | EEA, WISE Water Framework Directive database |
| `layers.gpkg`, layer `protected_areas` | Nationally designated protected areas; polygons simplified with a 1000 m tolerance (EPSG:3035) followed by `buffer(0)` | EEA, Common Database on Designated Areas (CDDA) v15 |
| `layers.gpkg`, layer `boundary` | Germany, national boundary | GADM v3.6, gadm.org |
| `construction_raster_reference.tif` | Construction cost raster of Yeates et al. (2024), unchanged values and georeferencing (axes flipped: pixel size −600, +600), lossless recompression | Yeates et al. (2024) |
| `emitters_clinker.csv` | 36 cement clinker installations, mean verified emissions 2015–2017 (t CO₂/yr), installation identifiers, plant-site coordinates (34) or postcode centroids (2), `location_basis` | Emissions: German Emissions Trading Authority (DEHSt), installation lists; plant sites: compiled cement plant locations; centroids: GeoNames postcodes |
| `sinks.csv` | Gas-network nodes used as hypothetical CO₂ destinations (Dornum, Zevenaar/Elten, Lubmin, and two further coastal nodes) | Kunz et al. (2017) node data set |

Vector layers are clipped to the grid extent plus a 20 km margin and keep the source
coordinate reference systems and attributes. Destinations are hypothetical transport end
points; no CO₂ export, injection or storage capacity is implied.

The CDDA simplification changes the rasterised 600 m masks (all cells touched) by 1 345 /
744 cells (only full detail / only simplified) of 39 229 national-park cells and 37 877 /
15 264 of 567 476 other protected-area cells (see `preparation_log.json`).
