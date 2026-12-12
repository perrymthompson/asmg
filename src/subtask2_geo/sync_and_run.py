"""Refresh source-native caches, build aligned layers, and map local outputs."""

import argparse
from pathlib import Path
import sys
from urllib.parse import urlparse
import webbrowser

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))

from src.subtask2_geo.fetch_hrea import (
    cache_hrea_cog,
    list_country_indicators,
    stream_hrea_bbox_to_df,
)
from src.subtask2_geo.aligned_store import (
    aligned_grid_dir,
    aligned_grid_is_current,
    save_aligned_grid,
    sha256_file,
)
from src.subtask2_geo.grid_builder import (
    aggregate_points_to_grid,
    build_analysis_grid,
)
from src.subtask2_geo.map_builder import build_aligned_impact_map
from src.subtask2_geo.native_store import NativeDataStore
from src.subtask2_geo.scoring import (
    DEFAULT_IMPACT_WEIGHTS,
    HREA_LIGHTSCORE_REFERENCE_BOUNDS,
    SOLAR_GHI_REFERENCE_BOUNDS,
    add_normalized_score,
    compute_impact_score,
)
from src.subtask2_geo.solar_layer import (
    add_ghi_to_grid,
    find_country_ghi_raster,
    refresh_solar_source_manifest,
)


def fetch_and_crunch_hrea_native(
    iso3_code: str,
    bboxes: list[tuple[float, float, float, float]],
    value_col: str = "lightscore",
    source_cache_dir: str | Path = "data/native_cache/sources/hrea/v1.1",
    refresh_source: bool = False,
) -> tuple[pd.DataFrame, dict]:
  """Cache the original HREA COG and extract its native-resolution pixels."""
  layers = list_country_indicators(iso3_code)
  light_layers = [x for x in layers if "lightscore" in x["href"].lower()]
  if not light_layers:
    raise RuntimeError(f"No lightscore GeoTIFF found for {iso3_code}.")

  chosen = light_layers[-1]
  cog_href = chosen["href"]
  country_code = iso3_code.strip().upper()
  asset_name = Path(urlparse(cog_href).path).name
  source_path = (
      Path(source_cache_dir)
      / country_code
      / "set_lightscore"
      / asset_name
  )
  raw_source = cache_hrea_cog(
      cog_href,
      source_path,
      refresh=refresh_source,
  )

  frames: list[pd.DataFrame] = []
  for bbox in bboxes:
    part = stream_hrea_bbox_to_df(
        cog_href=str(source_path),
        bbox=bbox,
        coarsen_factor=1,
        value_col=value_col,
        keep_native_res=True,
    )
    if not part.empty:
      frames.append(part)

  combined = (
      pd.concat(frames, ignore_index=True).drop_duplicates().reset_index(drop=True)
      if frames
      else pd.DataFrame(columns=["lat", "lon", value_col])
  )
  meta = {
      "provider": "HREA_S3_STAC",
      "iso3": country_code,
      "item_id": chosen["item_id"],
      "href": cog_href,
      "raw_source_path": raw_source["path"],
      "raw_source_size_bytes": raw_source["size_bytes"],
      "raw_source_sha256": raw_source["sha256"],
      "bboxes": bboxes,
      "resolution": "native",
  }
  return combined, meta


def main() -> None:
  parser = argparse.ArgumentParser(
      description="Align locally cached source layers and build the pilot map."
  )
  parser.add_argument(
      "--refresh",
      action="store_true",
      help=(
          "Refresh HREA and regenerate the Solar Atlas source manifest."
      ),
  )
  parser.add_argument(
      "--cell-size-m",
      type=float,
      default=1000.0,
      help="Aligned grid cell size in metres (default: 1000).",
  )
  parser.add_argument(
      "--no-open",
      action="store_true",
      help="Save HTML map without launching browser.",
  )
  args = parser.parse_args()

  data_dir = Path("data")
  store = NativeDataStore(data_dir / "native_cache")
  dataset_name = "hrea_som_hargeisa_native"
  pilot_bboxes = [(43.95, 9.48, 44.15, 9.63)]
  solar_cache_dir = (
      data_dir
      / "native_cache"
      / "sources"
      / "global_solar_atlas"
      / "v2"
  )

  if (
      args.refresh
      or not solar_cache_dir.is_dir()
      or not (solar_cache_dir / "source_manifest.json").is_file()
  ):
    print("[SYNC] Refreshing Solar Atlas source manifest...")
    refresh_solar_source_manifest(solar_cache_dir)

  has_native_data = store.exists(dataset_name, spatial=False)
  hrea_metadata = (
      store.get_metadata(dataset_name)
      if has_native_data
      else {}
  )
  hrea_source_metadata = hrea_metadata.get("source", {})
  cached_raw_hrea_path = hrea_source_metadata.get("raw_source_path")
  has_raw_hrea_source = bool(
      cached_raw_hrea_path and Path(cached_raw_hrea_path).is_file()
  )

  if args.refresh or not has_native_data or not has_raw_hrea_source:
    print(f"[SYNC] Caching and extracting '{dataset_name}' at native resolution...")
    df_native, meta = fetch_and_crunch_hrea_native(
        "SOM",
        pilot_bboxes,
        source_cache_dir=(
            data_dir / "native_cache" / "sources" / "hrea" / "v1.1"
        ),
        refresh_source=args.refresh,
    )
    saved_path = store.save_df(dataset_name, df_native, source_info=meta)
    print(f"[SYNC] Saved {len(df_native)} native rows -> {saved_path}")
  else:
    df_native = store.load_df(dataset_name)
    print(f"[CACHE] Loaded {len(df_native)} native rows from local cache.")

  solar_path = find_country_ghi_raster(
      solar_cache_dir,
      "SOM",
  )
  hrea_cache_path = store.data_file(dataset_name)
  hrea_metadata = store.get_metadata(dataset_name)
  sources = {
      "hrea_lightscore": {
          "provider": "HREA",
          "source": hrea_metadata.get("source", {}),
          "native_cache_file": str(hrea_cache_path),
          "sha256": sha256_file(hrea_cache_path),
      },
      "solar_ghi": {
          "provider": "Global Solar Atlas v2 / Solargis",
          "source_path": str(solar_path),
          "sha256": sha256_file(solar_path),
          "units": "kWh/m2/year",
          "reference_period": "1994-2018",
          "resampling": "area average",
      },
      "analysis_grid": {
          "region": "hargeisa_pilot",
          "bounds_wgs84": [float(value) for value in pilot_bboxes[0]],
          "crs": "EPSG:6933",
          "cell_size_m": args.cell_size_m,
          "alignment_version": 1,
      },
      "normalization": {
          "lightscore": {
              "bounds": list(HREA_LIGHTSCORE_REFERENCE_BOUNDS),
              "method": "fixed source scale from HREA raster statistics",
              "direction": "higher lightscore means lower need",
          },
          "ghi_kwh_m2_year": {
              "bounds": list(SOLAR_GHI_REFERENCE_BOUNDS),
              "method": "5th and 95th percentiles of valid native pixels",
              "baseline": "Global Solar Atlas v2: DJI, ERI, ETH, SOM, SDN",
              "valid_native_pixels": 53237452,
              "reference_period": "1994-2018",
              "direction": "higher GHI means higher solar suitability",
          },
      },
      "score_configuration": {
          "method": "weighted geometric mean",
          "weights": DEFAULT_IMPACT_WEIGHTS,
          "output_scale": [0.0, 100.0],
          "scope": "Provisional two-layer score; future layers are not included.",
      },
  }

  grid_root = data_dir / "aligned"
  aligned_dir = aligned_grid_dir(
      grid_root,
      region="hargeisa_pilot",
      crs="EPSG:6933",
      cell_size_m=args.cell_size_m,
  )
  aligned_path = aligned_dir / "aligned_layers.parquet"
  if args.refresh or not aligned_grid_is_current(
      aligned_path,
      cell_size_m=args.cell_size_m,
      sources=sources,
  ):
    print(
        f"[ALIGN] Building {args.cell_size_m:g} m aligned HREA and solar layers..."
    )
    grid = build_analysis_grid(
        pilot_bboxes[0],
        cell_size_m=args.cell_size_m,
    )
    grid = aggregate_points_to_grid(
        grid,
        df_native,
        value_col="lightscore",
        cell_size_m=args.cell_size_m,
    )
    grid = add_ghi_to_grid(
        grid,
        [solar_path],
        cell_size_m=args.cell_size_m,
    )
    grid = add_normalized_score(
        grid,
        value_col="ghi_kwh_m2_year",
        score_col="score_solar_suitability",
        reference_bounds=SOLAR_GHI_REFERENCE_BOUNDS,
        higher_is_better=True,
    )
    aligned_grid = compute_impact_score(
        grid,
        light_col="lightscore",
        weights=DEFAULT_IMPACT_WEIGHTS,
        reference_bounds={
            "lightscore": HREA_LIGHTSCORE_REFERENCE_BOUNDS,
        },
    )
    aligned_path = save_aligned_grid(
        aligned_grid,
        root=grid_root,
        region="hargeisa_pilot",
        cell_size_m=args.cell_size_m,
        sources=sources,
    )
    print(f"[ALIGN] Saved aligned layers -> {aligned_path}")
  else:
    print(f"[CACHE] Using aligned local layers from {aligned_path}")

  map_path = build_aligned_impact_map(
      aligned_path,
      output_html="outputs/impact_map_native.html",
  )
  print(f"[MAP] Wrote {map_path}")
  if not args.no_open:
    webbrowser.open(map_path.as_uri())


if __name__ == "__main__":
  main()