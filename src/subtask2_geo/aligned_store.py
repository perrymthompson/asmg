"""Persist common-grid datasets separately from source-native caches."""

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re

import geopandas as gpd
from pyproj import CRS


def sha256_file(path: str | Path) -> str:
    """Return a file's SHA-256 digest using bounded memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def aligned_grid_dir(
    root: str | Path,
    region: str,
    crs: str,
    cell_size_m: float,
) -> Path:
    """Return a resolution-specific directory for aligned grid outputs."""
    if not math.isfinite(cell_size_m) or cell_size_m <= 0:
        raise ValueError("Cell size must be a positive finite number of metres.")
    if not re.fullmatch(r"[a-z0-9_-]+", region.lower()):
        raise ValueError("Region name may contain only letters, numbers, '_' or '-'.")

    crs_obj = CRS.from_user_input(crs)
    epsg = crs_obj.to_epsg()
    crs_name = f"epsg{epsg}" if epsg is not None else "projected"
    if cell_size_m >= 1000 and cell_size_m % 1000 == 0:
        resolution = f"{int(cell_size_m / 1000)}km"
    else:
        resolution = f"{cell_size_m:g}m"
    return (
        Path(root)
        / region.lower()
        / f"{crs_name}_{resolution}_v1"
    )


def save_aligned_grid(
    grid: gpd.GeoDataFrame,
    root: str | Path,
    region: str,
    cell_size_m: float,
    sources: dict,
) -> Path:
    """Write aligned layers and manifests using atomic file replacements."""
    if grid.empty:
        raise ValueError("Cannot save an empty aligned grid.")
    if grid.crs is None:
        raise ValueError("Aligned grid must have a declared CRS.")
    if not {"grid_id", "row", "col"}.issubset(grid.columns):
        raise ValueError("Aligned grid must contain grid_id, row, and col columns.")

    target_crs = CRS.from_user_input(grid.crs)
    output_dir = aligned_grid_dir(root, region, str(target_crs), cell_size_m)
    output_dir.mkdir(parents=True, exist_ok=True)

    data_path = output_dir / "aligned_layers.parquet"
    temp_data_path = output_dir / "aligned_layers.tmp.parquet"
    grid.to_parquet(temp_data_path, index=False)
    os.replace(temp_data_path, data_path)

    grid_spec = {
        "region": region,
        "crs": target_crs.to_string(),
        "cell_size_m": cell_size_m,
        "alignment_origin_m": [0, 0],
        "rows": [int(grid["row"].min()), int(grid["row"].max())],
        "columns": [int(grid["col"].min()), int(grid["col"].max())],
        "cells": len(grid),
        "bounds": [float(value) for value in grid.total_bounds],
    }
    manifest = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "grid_spec": grid_spec,
        "layers": {
            column: {
                "dtype": str(grid[column].dtype),
                "valid_cells": int(grid[column].notna().sum()),
            }
            for column in grid.columns
            if column not in {"geometry", "grid_id", "row", "col"}
        },
        "sources": sources,
        "data_file": data_path.name,
    }

    for name, content in (
        ("grid_spec.json", grid_spec),
        ("manifest.json", manifest),
    ):
        final_path = output_dir / name
        temp_path = output_dir / f"{name}.tmp"
        temp_path.write_text(
            json.dumps(content, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(temp_path, final_path)

    return data_path


def load_aligned_grid(path: str | Path) -> gpd.GeoDataFrame:
    """Load a persisted aligned GeoParquet layer table."""
    data_path = Path(path)
    if not data_path.is_file():
        raise FileNotFoundError(f"Aligned grid file not found: {data_path}")
    return gpd.read_parquet(data_path)


def aligned_grid_is_current(
    data_path: str | Path,
    cell_size_m: float,
    sources: dict,
) -> bool:
    """Check whether persisted aligned data matches its inputs and resolution."""
    data_file = Path(data_path)
    manifest_path = data_file.parent / "manifest.json"
    if not data_file.is_file() or not manifest_path.is_file():
        return False

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    grid_spec = manifest.get("grid_spec", {})
    return (
        grid_spec.get("cell_size_m") == cell_size_m
        and manifest.get("sources") == sources
    )
