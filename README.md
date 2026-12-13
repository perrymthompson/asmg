# Africa Solar Micro-Grid Project

This repository contains geospatial tools for African solar micro-grid
planning, with a placeholder for a future system-modeling pipeline:

- `src/subtask1_system/`: reserved for photovoltaic and battery energy storage
  simulation and levelized cost of energy analysis; not implemented yet.
- `src/subtask2_geo/`: spatial scoring and Humanitarian Response Environmental
  Analysis pipeline.

## Local Setup

Python 3.12 or newer is required by the pinned geospatial dependencies.

Create a virtual environment and install the project dependencies:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The `data/` directory is reserved for local caches and downloaded datasets.
It is ignored by Git.

## Geospatial Pilot

The supported entry point for the Hargeisa geospatial pilot is:

```powershell
python src\subtask2_geo\sync_and_run.py
```

Add `--no-open` to save the HTML map without opening a browser. Use
`--refresh` to re-fetch HREA, refresh the Solar Atlas source manifest, and
rebuild aligned layers. The native source cache at
`data\native_cache\sources\global_solar_atlas\v2\` is the authoritative
location for Solar Atlas GeoTIFFs; add or replace provider files there before
refreshing. The map is written to
`outputs\impact_map_native.html`.

`src\subtask2_geo\run_pipeline.py` is a compatibility wrapper for the same
Hargeisa pilot; use `sync_and_run.py` for that pilot. The separate regional
pipeline is described below.

The source and aligned-data folders are separate:

- `data\native_cache\sources\global_solar_atlas\v2\` holds the unchanged
  Solar Atlas source files, with a SHA-256 source manifest.
- `data\native_cache\sources\hrea\v1.1\SOM\set_lightscore\` holds the unchanged
  HREA source COG used for the pilot.
- `data\native_cache\` also holds HREA's native-resolution pilot extraction
  as Parquet; that extraction is distinct from the original COG.
- `data\aligned\hargeisa_pilot\epsg6933_1km_v1\aligned_layers.parquet` holds
  the HREA and solar values summarized onto the same aligned 1 km cell
  polygons. `grid_spec.json` and `manifest.json` record the grid and inputs.
- `data\aligned\hargeisa_pilot\epsg6933_250m_v1\` is a separate output when
  running with `--cell-size-m 250`; it does not overwrite the 1 km result.

For example, build the separate 250 m pilot output with:

```powershell
python src\subtask2_geo\sync_and_run.py --cell-size-m 250 --no-open
```

Changing the cell size creates a separate aligned dataset and requires
reprocessing. A finer grid does not add detail beyond the source data's native
resolution.

The map builder reads the saved aligned file, not live sources or an
in-memory-only processing result. The grid data can be reused by analysis
without rebuilding unless a source hash or grid resolution changes.

The solar layer uses `GHI.tif`: annual average global horizontal irradiation
in kWh/m²/year, covering 1994–2018. It is averaged onto the common grid and
retained as its own measure. Source attribution: Global Solar Atlas v2 /
Solargis, supported by ESMAP and the World Bank; the source metadata lists a
Creative Commons Attribution 4.0 International license.

The map displays separate 0-1 component scores for energy need and solar
suitability, plus a provisional 0-100 impact-priority score. The current
composite is the weighted geometric mean of those two components, with equal
default weights (0.5 each):

```text
impact priority = 100 × need_score^0.5 × solar_suitability_score^0.5
```

This makes high priority require both unmet energy need and suitable solar
resource; if either component is zero, the composite is zero. The weights can
be adjusted through `compute_impact_score(..., weights=...)` in
`src\subtask2_geo\scoring.py`. The map tooltip and aligned GeoParquet retain
both component scores so the combined result remains inspectable. This is
still a pilot score: population, terrain, demand, costs, and other planned
layers are not yet included.

Normalization uses fixed references rather than recalculating from each
selected map area: HREA lightscore uses its documented 0-1 range, and GHI uses
the 5th/95th percentile cutoffs (1,981.481 and 2,401.154 kWh/m²/year) from
53,237,452 valid native pixels in the available Djibouti, Eritrea, Ethiopia,
Somalia, and Sudan Solar Atlas rasters. The cutoff values are recorded in the
aligned-data manifest and are not recalculated per run. South Sudan is not in
that solar baseline.

## Regional Layer Stack and Impact Map

The six-country regional pipeline aligns each source layer to a shared,
equal-area grid and writes the result as a multiband GeoTIFF:

```powershell
python src\subtask2_geo\regional_pipeline.py --no-open
```

By default, the grid is 1 km and covers Djibouti, Eritrea, Ethiopia, Somalia,
Sudan, and South Sudan. Change the cell size with `--cell-size-m`, for example
`--cell-size-m 2000` for 2 km cells. The minimum is 250 m; a finer regional
grid increases processing time and output size substantially and does not add
detail beyond the input datasets.

The registry and score configuration are both in
`src\subtask2_geo\scoring.py`. The current aligned stack includes every layer
in the local Solar Atlas cache (annual GHI, DNI, DIF, GTI, PVOUT, OPTA, TEMP,
and monthly PVOUT for January through December) and the HREA settlement
lightscore, `rade9lnmu` nighttime radiance, settlement population, proportion
of nights lit, and standardized light residual. Dated HREA layers use 2020;
settlement population is the undated HREA product. Source GeoTIFFs are kept
unchanged in `data\native_cache\sources\`; aligned values, grid metadata,
source hashes, units, and valid-cell counts are written under
`data\aligned\horn_sudan\epsg6933_1km_v2\` (the folder name changes with grid
resolution).

Solar Atlas rasters cover Djibouti, Eritrea, Ethiopia, Somalia, South Sudan,
and Sudan. The pipeline does not borrow neighboring-country values: solar
bands are NoData where no source raster covers a cell, and the composite
remains NoData where any positively weighted score input is missing. HREA
rasters are settlement or nighttime-light products, not a complete census of
every 1 km cell.
NoData means the source has no value; it must not be interpreted as zero.
Natural Earth maps Somaliland separately; its geometry is included in
Somalia's data mask while its outline remains visible.

All raw inputs, configured component scores, and the combined score are
retained as named bands in `regional_layers.tif`. Each is also a switchable
map overlay. Raw-layer colours use a display stretch recorded in the layer
name; score overlays use the common 0-100 display scale.

### Changing the impact score

Only the established light-need and GHI-suitability components contribute to
the default score. They each have weight `0.5`; the formula is a weighted
geometric mean, so a zero component produces a zero impact score. All
monotonic score components have fixed bounds and directions in
`SCORING_COMPONENTS` in `scoring.py`. Set a component's `weight` to `0` to
exclude it or a positive value to include it; equal active weights give equal
influence. Then rerun the regional pipeline to rebuild the score and map.

The lightscore and proportion-lit bounds use their documented 0-1 ranges, and
the existing GHI reference uses its fixed Solar Atlas baseline. Bounds for the
other scoreable layers use the 5th and 95th percentiles of valid values in the
aligned 1 km Horn-Sudan raster. Population instead uses zero as its lower
bound and its 95th percentile as its upper bound. Values outside bounds are
clipped to 0 or 1. These references are fixed and are not recalculated for
each run. The OPTA layer remains map-only because an optimal panel tilt angle
has no meaningful "higher is better" direction without a specified
installation tilt.

GHI and PVOUT represent related solar-resource evidence, and the HREA light
measures are related lighting evidence; including several related components
can count similar evidence more than once. Also, the combined score remains
NoData wherever any positively weighted layer is missing.

To add another Solar Atlas or HREA input, add its source name, units,
resampling method, and display label to `LAYER_CONFIG`; the pipeline then
aligns it and includes it in the cache and map.

The current grid uses EPSG:6933 and is aligned to the same origin for each
cell size. Raster overlays are warped to Web Mercator for Leaflet display.
Basemap tiles require an internet connection.
