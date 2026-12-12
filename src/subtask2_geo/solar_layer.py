"""Load and align Global Solar Atlas irradiation rasters."""

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import CRS
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds


_COUNTRY_NAMES = {
    "DJI": "Djibouti",
    "ERI": "Eritrea",
    "ETH": "Ethiopia",
    "SOM": "Somalia",
    "SDN": "Sudan",
    "SSD": "South Sudan",
}


def _source_relative_path(
    source_path: Path,
    source_root: Path,
) -> Path:
    """Skip one redundant single-directory extraction wrapper."""
    relative_parts = list(source_path.relative_to(source_root).parts)
    if len(relative_parts) > 1:
        wrapper = source_root / relative_parts[0]
        contents = list(wrapper.iterdir())
        if (
            len(contents) == 1
            and contents[0].is_dir()
            and contents[0].name == relative_parts[1]
        ):
            relative_parts.pop(0)
    return Path(*relative_parts)


def sync_local_solar_sources(
    source_dir: str | Path,
    cache_dir: str | Path,
) -> None:
    """Copy provider files unchanged into the persistent native-source cache."""
    source_root = Path(source_dir)
    if not source_root.is_dir():
        raise FileNotFoundError(
            f"Solar source directory not found for refresh: {source_root}"
        )

    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    copied_destinations = set()
    for source_path in source_root.rglob("*"):
        if not source_path.is_file():
            continue
        relative_path = _source_relative_path(source_path, source_root)
        destination = cache_root / relative_path
        if destination in copied_destinations:
            raise RuntimeError(
                f"Multiple Solar Atlas source files map to {destination}."
            )
        copied_destinations.add(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, destination)

    refresh_solar_source_manifest(cache_root, source_root)


def refresh_solar_source_manifest(
    cache_dir: str | Path,
    source_dir: str | Path | None = None,
) -> None:
    """Rebuild the manifest for Solar Atlas files already in the native cache."""
    cache_root = Path(cache_dir)
    if not cache_root.is_dir():
        raise FileNotFoundError(
            f"Solar source cache directory not found: {cache_root}"
        )

    files = []
    manifest_path = cache_root / "source_manifest.json"
    for cached_path in sorted(cache_root.rglob("*")):
        if not cached_path.is_file() or cached_path == manifest_path:
            continue
        digest = hashlib.sha256()
        with cached_path.open("rb") as cached_file:
            for chunk in iter(lambda: cached_file.read(1024 * 1024), b""):
                digest.update(chunk)
        files.append(
            {
                "path": str(cached_path.relative_to(cache_root)),
                "size_bytes": cached_path.stat().st_size,
                "sha256": digest.hexdigest(),
            }
        )

    manifest = {
        "provider": "Global Solar Atlas v2 / Solargis",
        "license": "CC BY 4.0",
        "copied_from": str(source_dir or cache_root),
        "copied_at_utc": datetime.now(timezone.utc).isoformat(),
        "file_count": len(files),
        "files": files,
    }
    temp_manifest_path = manifest_path.with_suffix(".tmp")
    temp_manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temp_manifest_path.replace(manifest_path)


def find_country_solar_raster(
    data_dir: str | Path,
    iso3_code: str,
    source_layer: str,
) -> Path:
    """Find one country's Solar Atlas raster by its provider layer name."""
    country_name = _COUNTRY_NAMES.get(iso3_code.strip().upper())
    if country_name is None:
        raise ValueError(f"No solar raster country mapping for '{iso3_code}'.")
    if not source_layer or Path(source_layer).name != source_layer:
        raise ValueError(f"Invalid Solar Atlas layer name: '{source_layer}'.")

    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Solar data directory not found: {root}")

    matches = [
        path
        for path in root.rglob(f"{source_layer}.tif")
        if " ".join(
            path.relative_to(root).parts[0]
            .replace("-", " ")
            .replace("_", " ")
            .split()
        )
        .casefold()
        .startswith(f"{country_name.casefold()} ")
    ]
    if not matches:
        raise FileNotFoundError(
            f"No {source_layer} GeoTIFF found for {country_name} under {root}."
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"Found multiple {source_layer} GeoTIFFs for {country_name}: "
            f"{matches}"
        )
    return matches[0]


def find_country_ghi_raster(data_dir: str | Path, iso3_code: str) -> Path:
    """Find one country's annual Global Horizontal Irradiation raster."""
    return find_country_solar_raster(data_dir, iso3_code, "GHI")


def add_ghi_to_grid(
    grid: gpd.GeoDataFrame,
    raster_paths: list[str | Path],
    cell_size_m: float = 1000.0,
    value_col: str = "ghi_kwh_m2_year",
) -> gpd.GeoDataFrame:
    """Area-average annual GHI rasters onto an aligned metre-based grid."""
    if grid.empty:
        raise ValueError("Cannot add solar data to an empty grid.")
    if grid.crs is None:
        raise ValueError("Grid must have a declared CRS.")
    if not math.isfinite(cell_size_m) or cell_size_m <= 0:
        raise ValueError("Cell size must be a positive finite number of metres.")
    if not {"grid_id", "row", "col"}.issubset(grid.columns):
        raise ValueError("Grid must contain grid_id, row, and col columns.")

    target_crs = CRS.from_user_input(grid.crs)
    if (
        not target_crs.is_projected
        or not target_crs.axis_info
        or target_crs.axis_info[0].unit_conversion_factor != 1.0
    ):
        raise ValueError("Grid CRS must be projected and use metres.")

    grid_keys = grid[["grid_id", "row", "col"]].copy()
    if grid_keys.duplicated(["row", "col"]).any():
        raise ValueError("Grid row and column coordinates must be unique.")

    min_grid_row = int(grid_keys["row"].min())
    max_grid_row = int(grid_keys["row"].max())
    min_grid_col = int(grid_keys["col"].min())
    max_grid_col = int(grid_keys["col"].max())
    expected_cells = (
        (max_grid_row - min_grid_row + 1)
        * (max_grid_col - min_grid_col + 1)
    )
    if expected_cells != len(grid_keys):
        raise ValueError("Grid must contain a complete rectangular row/column range.")

    chunks = []
    for raster_path in raster_paths:
        with rasterio.open(raster_path) as source:
            if source.crs is None:
                raise ValueError(f"Solar raster has no CRS: {raster_path}")

            left, bottom, right, top = transform_bounds(
                source.crs,
                target_crs,
                *source.bounds,
                densify_pts=21,
            )
            min_col = max(min_grid_col, math.floor(left / cell_size_m))
            max_col = min(
                max_grid_col,
                math.ceil(right / cell_size_m) - 1,
            )
            min_row = max(min_grid_row, math.floor(bottom / cell_size_m))
            max_row = min(
                max_grid_row,
                math.ceil(top / cell_size_m) - 1,
            )
            if min_col > max_col or min_row > max_row:
                continue

            height = max_row - min_row + 1
            width = max_col - min_col + 1
            destination = np.full((height, width), np.nan, dtype="float32")
            destination_transform = from_origin(
                min_col * cell_size_m,
                (max_row + 1) * cell_size_m,
                cell_size_m,
                cell_size_m,
            )
            reproject(
                source=rasterio.band(source, 1),
                destination=destination,
                src_transform=source.transform,
                src_crs=source.crs,
                src_nodata=source.nodata,
                dst_transform=destination_transform,
                dst_crs=target_crs,
                dst_nodata=np.nan,
                resampling=Resampling.average,
            )

            values = destination.ravel()
            valid = np.isfinite(values)
            if not valid.any():
                continue

            rows = np.repeat(
                np.arange(max_row, min_row - 1, -1),
                width,
            )
            cols = np.tile(
                np.arange(min_col, max_col + 1),
                height,
            )
            chunk = pd.DataFrame(
                {
                    "row": rows[valid],
                    "col": cols[valid],
                    value_col: values[valid],
                }
            )
            chunks.append(
                grid_keys.merge(chunk, on=["row", "col"], how="inner")[
                    ["grid_id", value_col]
                ]
            )

    if not chunks:
        raise ValueError("No valid solar raster data overlaps the analysis grid.")

    solar_values = (
        pd.concat(chunks, ignore_index=True)
        .groupby("grid_id", as_index=False)[value_col]
        .mean()
    )
    return grid.merge(solar_values, on="grid_id", how="left")
