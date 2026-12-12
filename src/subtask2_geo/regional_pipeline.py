"""Build aligned regional rasters and an editable multi-layer impact map."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sys
from urllib.parse import urlparse
import urllib.request

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform_bounds

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.subtask2_geo.aligned_store import sha256_file
from src.subtask2_geo.fetch_hrea import (
    cache_hrea_cog,
    list_country_indicators,
)
from src.subtask2_geo.map_builder import build_regional_raster_map
from src.subtask2_geo.scoring import (
    LAYER_CONFIG,
    SCORING_COMPONENTS,
    compute_array_impact_score,
)
from src.subtask2_geo.solar_layer import (
    find_country_solar_raster,
    refresh_solar_source_manifest,
)


COUNTRIES = {
    "DJI": "Djibouti",
    "ERI": "Eritrea",
    "ETH": "Ethiopia",
    "SOM": "Somalia",
    "SDN": "Sudan",
    "SSD": "South Sudan",
}
TARGET_CRS = "EPSG:6933"
NODATA = -9999.0
MIN_CELL_SIZE_M = 250.0
NATURAL_EARTH_URL = (
    "https://naturalearth.s3.amazonaws.com/50m_cultural/"
    "ne_50m_admin_0_countries.zip"
)


def select_latest_common_hrea_year(
    assets_by_country: dict[str, list[dict]],
    indicator: str = "set_lightscore",
    requested_year: int | None = None,
) -> tuple[int, dict[str, dict]]:
    """Choose a dated HREA indicator year available in every target country."""
    years_by_country: dict[str, dict[int, dict]] = {}
    indicator_pattern = re.compile(
        rf"_{re.escape(indicator)}_(\d{{4}})$",
        re.IGNORECASE,
    )
    for code in COUNTRIES:
        dated_assets = {}
        for asset in assets_by_country.get(code, []):
            item_id = str(asset.get("item_id", ""))
            match = indicator_pattern.search(item_id)
            if match:
                dated_assets[int(match.group(1))] = asset
        if not dated_assets:
            display_indicator = indicator.removeprefix("set_")
            raise ValueError(
                f"No dated HREA {display_indicator} asset found for {code}."
            )
        years_by_country[code] = dated_assets

    common_years = set.intersection(
        *(set(assets) for assets in years_by_country.values())
    )
    if not common_years:
        available = {
            code: sorted(assets)
            for code, assets in years_by_country.items()
        }
        display_indicator = indicator.removeprefix("set_")
        raise ValueError(
            f"No HREA {display_indicator} year is available for all target "
            f"countries: {available}."
        )
    if requested_year is not None and requested_year not in common_years:
        raise ValueError(
            f"HREA {indicator} year {requested_year} is not available in "
            f"every target country; common years are {sorted(common_years)}."
        )
    year = requested_year if requested_year is not None else max(common_years)
    return year, {
        code: years[year]
        for code, years in years_by_country.items()
    }


def select_common_hrea_static_assets(
    assets_by_country: dict[str, list[dict]],
    indicator: str,
) -> dict[str, dict]:
    """Select one undated HREA indicator asset for every target country."""
    selected = {}
    for code in COUNTRIES:
        item_suffix = f"_{indicator}".casefold()
        matches = [
            asset
            for asset in assets_by_country.get(code, [])
            if str(asset.get("item_id", "")).casefold().endswith(item_suffix)
        ]
        if not matches:
            raise ValueError(
                f"No static HREA {indicator} asset found for {code}."
            )
        if len(matches) > 1:
            raise ValueError(
                f"Multiple static HREA {indicator} assets found for {code}."
            )
        selected[code] = matches[0]
    return selected


def _write_json(path: Path, payload: dict) -> None:
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temp_path, path)


def _ensure_boundaries(path: Path, refresh: bool) -> dict:
    if refresh or not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(path.suffix + ".part")
        try:
            with urllib.request.urlopen(NATURAL_EARTH_URL, timeout=60) as response:
                with temp_path.open("wb") as target:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        target.write(chunk)
            os.replace(temp_path, path)
        finally:
            if temp_path.exists():
                temp_path.unlink()
    return {
        "provider": "Natural Earth",
        "dataset": "50m Admin 0 Countries",
        "version": "5.1.1",
        "url": NATURAL_EARTH_URL,
        "license": "Public domain",
        "path": str(path),
        "sha256": sha256_file(path),
    }


def _resolve_hrea_sources(
    source_root: Path,
    refresh: bool,
) -> tuple[dict[str, int | str], dict[str, dict[str, dict]]]:
    """Cache each HREA layer declared in LAYER_CONFIG for all countries."""
    manifest_path = source_root / "regional_layers_manifest.json"
    hrea_layers = {
        key: config
        for key, config in LAYER_CONFIG.items()
        if config["source"] == "hrea"
    }
    if not refresh and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        cached_layers = manifest.get("layers", {})
        valid = True
        for layer_key in hrea_layers:
            for code in COUNTRIES:
                cached = cached_layers.get(layer_key, {}).get("countries", {}).get(code)
                if not cached:
                    valid = False
                    break
                path = source_root / cached["relative_path"]
                if (
                    not path.is_file()
                    or sha256_file(path) != cached.get("sha256")
                ):
                    valid = False
                    break
            if not valid:
                break
        if valid:
            sources = {
                layer_key: {
                    code: {
                        **source,
                        "path": source_root / source["relative_path"],
                    }
                    for code, source in cached_layers[layer_key][
                        "countries"
                    ].items()
                }
                for layer_key in hrea_layers
            }
            return manifest.get("years", {}), sources

    assets_by_country = {
        code: list_country_indicators(code)
        for code in COUNTRIES
    }
    sources_by_layer = {}
    years = {}
    manifest_layers = {}
    for layer_key, config in hrea_layers.items():
        indicator = config["indicator"]
        requested_year = config.get("year")
        if requested_year == "static":
            year = "static"
            assets = select_common_hrea_static_assets(
                assets_by_country,
                indicator,
            )
        else:
            year, assets = select_latest_common_hrea_year(
                assets_by_country,
                indicator=indicator,
                requested_year=requested_year,
            )
        years[layer_key] = year
        country_sources = {}
        for code, asset in assets.items():
            href = asset["href"]
            asset_name = Path(urlparse(href).path).name
            relative_path = Path(code) / indicator / asset_name
            cached = cache_hrea_cog(
                href,
                source_root / relative_path,
                refresh=refresh,
            )
            country_sources[code] = {
                "item_id": asset["item_id"],
                "href": href,
                "relative_path": str(relative_path),
                "path": Path(cached["path"]),
                "size_bytes": cached["size_bytes"],
                "sha256": cached["sha256"],
            }
        sources_by_layer[layer_key] = country_sources
        manifest_layers[layer_key] = {
            "indicator": indicator,
            "year": year,
            "countries": {
                code: {
                    key: value
                    for key, value in source.items()
                    if key != "path"
                }
                for code, source in country_sources.items()
            },
        }

    manifest = {
        "provider": "HREA v1.1",
        "years": years,
        "layers": manifest_layers,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    source_root.mkdir(parents=True, exist_ok=True)
    _write_json(manifest_path, manifest)
    return years, sources_by_layer


def _select_regional_boundaries(
    boundaries: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    if not {"ADMIN", "ISO_A3"}.issubset(boundaries.columns):
        raise ValueError("Natural Earth boundaries are missing ADMIN or ISO_A3.")
    region = boundaries[boundaries["ISO_A3"].isin(COUNTRIES)].copy()
    somaliland = boundaries[
        boundaries["ADMIN"].astype(str).str.casefold() == "somaliland"
    ].copy()
    if somaliland.empty:
        raise ValueError(
            "Natural Earth boundaries are missing the Somaliland feature "
            "needed to include Hargeisa in Somalia's data mask."
        )
    somaliland["ISO_A3"] = "SOM"
    found = set(region["ISO_A3"])
    missing = set(COUNTRIES).difference(found)
    if missing:
        raise ValueError(f"Country boundaries are missing: {sorted(missing)}.")
    region = gpd.GeoDataFrame(
        pd.concat([region, somaliland], ignore_index=True),
        geometry="geometry",
        crs=boundaries.crs,
    )
    region.loc[
        region["ADMIN"].astype(str).str.casefold() == "somaliland",
        "ADMIN",
    ] = "Somaliland (data assigned to Somalia)"
    return region[["ADMIN", "ISO_A3", "geometry"]].to_crs(TARGET_CRS)


def _load_boundaries(path: Path) -> gpd.GeoDataFrame:
    boundaries = gpd.read_file(f"zip://{path.resolve()}")
    return _select_regional_boundaries(boundaries)


def _create_country_grid(
    region: gpd.GeoDataFrame,
    cell_size_m: float,
) -> tuple[np.ndarray, Affine, int, int]:
    if not math.isfinite(cell_size_m) or cell_size_m < MIN_CELL_SIZE_M:
        raise ValueError(
            f"Regional analysis requires a cell size of at least "
            f"{MIN_CELL_SIZE_M:g} m."
        )
    left, bottom, right, top = region.total_bounds
    left = math.floor(left / cell_size_m) * cell_size_m
    bottom = math.floor(bottom / cell_size_m) * cell_size_m
    right = math.ceil(right / cell_size_m) * cell_size_m
    top = math.ceil(top / cell_size_m) * cell_size_m
    width = int(round((right - left) / cell_size_m))
    height = int(round((top - bottom) / cell_size_m))
    if width <= 0 or height <= 0:
        raise ValueError("Regional grid has invalid dimensions.")

    transform = from_origin(left, top, cell_size_m, cell_size_m)
    code_to_number = {
        code: number
        for number, code in enumerate(COUNTRIES, start=1)
    }
    country_ids = rasterize(
        [
            (geometry, code_to_number[code])
            for code, geometry in zip(region["ISO_A3"], region.geometry)
        ],
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=False,
    )
    if not np.any(country_ids):
        raise ValueError("Country boundaries do not overlap the regional grid.")
    return country_ids, transform, width, height


def _warp_source_to_grid(
    source_path: Path,
    shape: tuple[int, int],
    transform: Affine,
    resampling: str = "average",
) -> np.ndarray:
    values = np.full(shape, np.nan, dtype="float32")
    method = getattr(Resampling, resampling, None)
    if method is None:
        raise ValueError(f"Unsupported raster resampling method: {resampling}.")
    with rasterio.open(source_path) as source:
        if source.crs is None:
            raise ValueError(f"Source raster has no CRS: {source_path}")
        reproject(
            source=rasterio.band(source, 1),
            destination=values,
            src_transform=source.transform,
            src_crs=source.crs,
            src_nodata=source.nodata,
            dst_transform=transform,
            dst_crs=TARGET_CRS,
            dst_nodata=np.nan,
            resampling=method,
            num_threads=2,
        )
    return values


def _aligned_inputs_are_current(
    raster_path: Path,
    manifest_path: Path,
    inputs: dict,
) -> bool:
    if not raster_path.is_file() or not manifest_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return (
        json.dumps(manifest.get("inputs"), sort_keys=True)
        == json.dumps(inputs, sort_keys=True)
        and manifest.get("raster_sha256") == sha256_file(raster_path)
    )


def _get_layer_sources(
    layer_key: str,
    layer_config: dict,
    hrea_sources: dict[str, dict[str, dict]],
    solar_sources: dict[str, dict[str, Path]],
) -> dict[str, dict]:
    if layer_config["source"] == "hrea":
        return hrea_sources[layer_key]
    return {
        code: {"path": path}
        for code, path in solar_sources.get(layer_key, {}).items()
    }


def _build_regional_raster(
    raster_path: Path,
    manifest_path: Path,
    grid_spec_path: Path,
    boundaries: gpd.GeoDataFrame,
    cell_size_m: float,
    hrea_sources: dict[str, dict[str, dict]],
    solar_sources: dict[str, dict[str, Path]],
    inputs: dict,
) -> None:
    country_ids, transform, width, height = _create_country_grid(
        boundaries,
        cell_size_m,
    )
    shape = (height, width)
    layer_coverage = {}
    country_masks = {
        code: country_ids == number
        for number, code in enumerate(COUNTRIES, start=1)
    }

    score_band_names = [
        name
        for name, component in SCORING_COMPONENTS.items()
        if component["bounds"] is not None
    ]
    impact_band = len(LAYER_CONFIG) + len(score_band_names) + 1
    band_count = impact_band
    raster_path.parent.mkdir(parents=True, exist_ok=True)
    temp_raster_path = raster_path.with_name(
        f"{raster_path.stem}.tmp{raster_path.suffix}"
    )
    try:
        with rasterio.open(
            temp_raster_path,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=band_count,
            dtype="float32",
            crs=TARGET_CRS,
            transform=transform,
            nodata=NODATA,
            tiled=True,
            blockxsize=256,
            blockysize=256,
            compress="deflate",
            predictor=3,
            BIGTIFF="IF_SAFER",
        ) as destination:
            for band_number, (layer_key, config) in enumerate(
                LAYER_CONFIG.items(),
                start=1,
            ):
                values = np.full(shape, np.nan, dtype="float32")
                sources = _get_layer_sources(
                    layer_key,
                    config,
                    hrea_sources,
                    solar_sources,
                )
                country_coverage = {}
                for code in COUNTRIES:
                    source = sources.get(code)
                    if source is None:
                        country_coverage[code] = 0
                        continue
                    source_path = Path(source.get("path", ""))
                    if not source_path.is_file():
                        country_coverage[code] = 0
                        continue
                    source_values = _warp_source_to_grid(
                        source_path,
                        shape,
                        transform,
                        resampling=config["resampling"],
                    )
                    valid = country_masks[code] & np.isfinite(source_values)
                    values[valid] = source_values[valid]
                    country_coverage[code] = int(valid.sum())
                    del source_values

                valid_count = int(np.isfinite(values).sum())
                if valid_count == 0:
                    raise ValueError(
                        f"Layer '{layer_key}' has no valid cells in the "
                        "regional grid."
                    )
                destination.write(
                    np.where(np.isfinite(values), values, NODATA),
                    band_number,
                )
                destination.set_band_description(band_number, layer_key)
                layer_coverage[layer_key] = {
                    "valid_cells": valid_count,
                    "valid_cells_by_country": country_coverage,
                    "units": config["units"],
                    "label": config["label"],
                }
                print(
                    f"[COVERAGE] {layer_key}: {valid_count:,} cells"
                )
                del values

            score_band_index = {
                score_name: len(LAYER_CONFIG) + index
                for index, score_name in enumerate(score_band_names, start=1)
            }
            for score_name, band_number in score_band_index.items():
                destination.set_band_description(
                    band_number,
                    score_name,
                )
            destination.set_band_description(impact_band, "impact_score")

            raw_band_index = {
                layer_key: index
                for index, layer_key in enumerate(LAYER_CONFIG, start=1)
            }

        with rasterio.open(temp_raster_path, "r+") as destination:
            for _, window in destination.block_windows(1):
                raw_values = {}
                for layer_key, band_number in raw_band_index.items():
                    band_values = destination.read(
                        band_number,
                        window=window,
                        masked=True,
                    )
                    raw_values[layer_key] = np.ma.filled(
                        band_values,
                        np.nan,
                    ).astype("float32", copy=False)
                score_values, impact_values = compute_array_impact_score(
                    raw_values,
                )
                for score_name, values in score_values.items():
                    destination.write(
                        np.where(np.isfinite(values), values, NODATA),
                        score_band_index[score_name],
                        window=window,
                    )
                destination.write(
                    np.where(
                        np.isfinite(impact_values),
                        impact_values,
                        NODATA,
                    ),
                    impact_band,
                    window=window,
                )
                del raw_values, score_values, impact_values

            destination.update_tags(
                region="horn_sudan",
                cell_size_m=str(cell_size_m),
                country_codes=",".join(COUNTRIES),
                score_method="weighted geometric mean",
                score_configuration=json.dumps(
                    SCORING_COMPONENTS,
                    sort_keys=True,
                ),
            )
            destination.build_overviews(
                [2, 4, 8, 16],
                Resampling.average,
            )
            destination.update_tags(
                ns="rio_overview",
                resampling="average",
            )
        os.replace(temp_raster_path, raster_path)
    finally:
        if temp_raster_path.exists():
            temp_raster_path.unlink()

    total_country_cells = int(np.count_nonzero(country_ids))
    layer_manifest = {}
    with rasterio.open(raster_path) as aligned:
        for band_number, (layer_key, config) in enumerate(
            LAYER_CONFIG.items(),
            start=1,
        ):
            layer_manifest[layer_key] = {
                **layer_coverage[layer_key],
                "band": band_number,
                "source": config["source"],
                "resampling": config["resampling"],
            }
        for score_name, band_number in score_band_index.items():
            layer_manifest[score_name] = {
                "band": band_number,
                "range": [0.0, 1.0],
                "valid_cells": int(
                    np.count_nonzero(
                        aligned.read(band_number, masked=True).mask == 0
                    )
                ),
                "direction": "higher means greater priority component score",
            }
        layer_manifest["impact_score"] = {
            "band": impact_band,
            "range": [0.0, 100.0],
            "valid_cells": int(
                np.count_nonzero(
                    aligned.read(impact_band, masked=True).mask == 0
                )
            ),
            "method": "weighted geometric mean",
        }

    grid_spec = {
        "region": "horn_sudan",
        "crs": TARGET_CRS,
        "cell_size_m": cell_size_m,
        "width": width,
        "height": height,
        "cells_in_bounds": width * height,
        "country_cells": total_country_cells,
        "bounds": [
            float(transform.c),
            float(transform.f - height * cell_size_m),
            float(transform.c + width * cell_size_m),
            float(transform.f),
        ],
        "alignment_origin_m": [0, 0],
        "country_codes": list(COUNTRIES),
    }
    _write_json(grid_spec_path, grid_spec)
    _write_json(
        manifest_path,
        {
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "inputs": inputs,
            "grid_spec": grid_spec,
            "layers": layer_manifest,
            "scoring_components": SCORING_COMPONENTS,
            "raster_file": raster_path.name,
            "raster_sha256": sha256_file(raster_path),
        },
    )


def _layer_source_records(
    solar_root: Path,
    hrea_years: dict[str, int],
    hrea_sources: dict[str, dict[str, dict]],
    solar_sources: dict[str, dict[str, Path]],
) -> dict:
    records = {}
    for layer_key, config in LAYER_CONFIG.items():
        if config["source"] == "hrea":
            records[layer_key] = {
                "provider": "HREA v1.1",
                "indicator": config["indicator"],
                "year": hrea_years[layer_key],
                "resampling": config["resampling"],
                "countries": {
                    code: {
                        "item_id": source["item_id"],
                        "href": source["href"],
                        "sha256": source["sha256"],
                    }
                    for code, source in hrea_sources[layer_key].items()
                },
            }
        else:
            country_records = {}
            for code, path in solar_sources.get(layer_key, {}).items():
                country_records[code] = {
                    "path": str(path),
                    "sha256": sha256_file(path),
                }
            records[layer_key] = {
                "provider": "Global Solar Atlas v2 / Solargis",
                "source_layer": config["source_layer"],
                "units": config["units"],
                "resampling": config["resampling"],
                "countries": country_records,
                "missing_countries": sorted(
                    set(COUNTRIES).difference(country_records)
                ),
            }
    records["analysis_grid"] = {
        "processing_version": 3,
        "region": "horn_sudan",
        "country_codes": list(COUNTRIES),
        "boundary_mask_policy": (
            "Include Natural Earth Somaliland geometry in Somalia data mask."
        ),
    }
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Align source layers and build a configurable impact-priority "
            "map for the Horn of Africa and Sudan."
        )
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help=(
            "Refresh HREA rasters and boundaries, and rebuild the Solar "
            "Atlas source manifest."
        ),
    )
    parser.add_argument(
        "--cell-size-m",
        type=float,
        default=1000.0,
        help=(
            "Aligned grid cell size in metres (minimum 250; default 1000). "
            "Smaller grids require substantially more storage and processing."
        ),
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Save the HTML map without launching a browser.",
    )
    args = parser.parse_args()
    if (
        not math.isfinite(args.cell_size_m)
        or args.cell_size_m < MIN_CELL_SIZE_M
    ):
        parser.error(
            f"Regional analysis requires --cell-size-m of at least "
            f"{MIN_CELL_SIZE_M:g}."
        )

    data_dir = Path("data")
    source_root = data_dir / "native_cache" / "sources"
    hrea_root = source_root / "hrea" / "v1.1"
    solar_root = source_root / "global_solar_atlas" / "v2"
    if (
        args.refresh
        or not (solar_root / "source_manifest.json").is_file()
    ):
        print("[SYNC] Refreshing Solar Atlas source manifest...")
        refresh_solar_source_manifest(solar_root)

    hrea_years, hrea_sources = _resolve_hrea_sources(
        hrea_root,
        refresh=args.refresh,
    )
    for layer_key, year in hrea_years.items():
        print(f"[SOURCE] HREA {layer_key} year: {year}.")

    solar_sources = {}
    for layer_key, config in LAYER_CONFIG.items():
        if config["source"] != "solar":
            continue
        layer_sources = {}
        for code in COUNTRIES:
            try:
                layer_sources[code] = find_country_solar_raster(
                    solar_root,
                    code,
                    config["source_layer"],
                )
            except FileNotFoundError:
                print(
                    f"[COVERAGE] No Solar Atlas {config['source_layer']} "
                    f"source for {code} ({COUNTRIES[code]})."
                )
        solar_sources[layer_key] = layer_sources

    boundary_path = (
        source_root
        / "natural_earth"
        / "v5.1.1"
        / "ne_50m_admin_0_countries.zip"
    )
    boundary_source = _ensure_boundaries(
        boundary_path,
        refresh=args.refresh,
    )
    boundaries = _load_boundaries(boundary_path)
    projected_boundaries = boundaries.to_crs(TARGET_CRS)
    source_records = _layer_source_records(
        solar_root,
        hrea_years,
        hrea_sources,
        solar_sources,
    )
    source_records["country_boundaries"] = boundary_source
    source_records["score_configuration"] = SCORING_COMPONENTS
    source_records["analysis_grid"].update(
        {
            "crs": TARGET_CRS,
            "cell_size_m": args.cell_size_m,
            "alignment_origin_m": [0, 0],
        }
    )

    size_label = f"{args.cell_size_m:g}m"
    if args.cell_size_m >= 1000 and args.cell_size_m % 1000 == 0:
        size_label = f"{int(args.cell_size_m / 1000)}km"
    output_dir = (
        data_dir
        / "aligned"
        / "horn_sudan"
        / f"epsg6933_{size_label}_v2"
    )
    raster_path = output_dir / "regional_layers.tif"
    manifest_path = output_dir / "manifest.json"
    grid_spec_path = output_dir / "grid_spec.json"

    if args.refresh or not _aligned_inputs_are_current(
        raster_path,
        manifest_path,
        source_records,
    ):
        print(
            f"[ALIGN] Building {args.cell_size_m:g} m layers for "
            f"{len(COUNTRIES)} countries..."
        )
        _build_regional_raster(
            raster_path=raster_path,
            manifest_path=manifest_path,
            grid_spec_path=grid_spec_path,
            boundaries=projected_boundaries,
            cell_size_m=args.cell_size_m,
            hrea_sources=hrea_sources,
            solar_sources=solar_sources,
            inputs=source_records,
        )
        print(f"[ALIGN] Saved regional raster -> {raster_path}")
    else:
        print(f"[CACHE] Using regional raster from {raster_path}")

    map_path = build_regional_raster_map(
        raster_path,
        boundaries,
        output_html="outputs/impact_map_horn_sudan.html",
        cell_size_m=args.cell_size_m,
    )
    print(f"[MAP] Wrote {map_path}")
    if not args.no_open:
        import webbrowser

        webbrowser.open(map_path.as_uri())


if __name__ == "__main__":
    main()
