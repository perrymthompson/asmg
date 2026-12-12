"""Build aligned analysis grids and native-resolution point geometries."""

import math

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from shapely.geometry import box


def build_analysis_grid(
    bounds: tuple[float, float, float, float],
    cell_size_m: float = 1000.0,
    source_crs: str = "EPSG:4326",
    target_crs: str = "EPSG:6933",
) -> gpd.GeoDataFrame:
    """Create aligned, equal-area grid cells covering a bounding box.

    Bounds use (min_x, min_y, max_x, max_y) in source_crs. Grid cells are
    aligned to multiples of cell_size_m in the target CRS.
    """
    min_x, min_y, max_x, max_y = bounds
    if not all(math.isfinite(value) for value in bounds):
        raise ValueError("Bounds must contain only finite coordinates.")
    if min_x >= max_x or min_y >= max_y:
        raise ValueError("Bounds must have positive width and height.")
    if not math.isfinite(cell_size_m) or cell_size_m <= 0:
        raise ValueError("Cell size must be a positive finite number of metres.")

    target = CRS.from_user_input(target_crs)
    if not target.is_projected or not target.axis_info:
        raise ValueError("Target CRS must be projected with metre units.")
    if target.axis_info[0].unit_conversion_factor != 1.0:
        raise ValueError("Target CRS must use metres as its coordinate units.")

    transformer = Transformer.from_crs(
        source_crs,
        target,
        always_xy=True,
    )
    left, bottom, right, top = transformer.transform_bounds(
        min_x,
        min_y,
        max_x,
        max_y,
        densify_pts=21,
    )

    min_col = math.floor(left / cell_size_m)
    max_col = math.ceil(right / cell_size_m) - 1
    min_row = math.floor(bottom / cell_size_m)
    max_row = math.ceil(top / cell_size_m) - 1

    records = []
    for row in range(min_row, max_row + 1):
        for col in range(min_col, max_col + 1):
            cell_left = col * cell_size_m
            cell_bottom = row * cell_size_m
            records.append(
                {
                    "grid_id": f"r{row}_c{col}",
                    "row": row,
                    "col": col,
                    "geometry": box(
                        cell_left,
                        cell_bottom,
                        cell_left + cell_size_m,
                        cell_bottom + cell_size_m,
                    ),
                }
            )

    return gpd.GeoDataFrame(records, geometry="geometry", crs=target)


def aggregate_points_to_grid(
    grid: gpd.GeoDataFrame,
    points: pd.DataFrame,
    value_col: str,
    cell_size_m: float,
    lon_col: str = "lon",
    lat_col: str = "lat",
    source_crs: str = "EPSG:4326",
) -> gpd.GeoDataFrame:
    """Average point values within their aligned analysis-grid cells."""
    required = {value_col, lon_col, lat_col}
    if not required.issubset(points.columns):
        raise ValueError(f"Point data must contain columns: {sorted(required)}.")
    if not {"row", "col"}.issubset(grid.columns) or grid.crs is None:
        raise ValueError("Grid must have row/col indexes and a declared CRS.")
    if not math.isfinite(cell_size_m) or cell_size_m <= 0:
        raise ValueError("Cell size must be a positive finite number of metres.")

    point_gdf = gpd.GeoDataFrame(
        points.copy(),
        geometry=gpd.points_from_xy(points[lon_col], points[lat_col]),
        crs=source_crs,
    ).to_crs(grid.crs)
    point_gdf[value_col] = pd.to_numeric(point_gdf[value_col], errors="coerce")
    point_gdf = point_gdf.dropna(subset=[value_col, "geometry"])
    if point_gdf.empty:
        raise ValueError(f"No valid point values found for '{value_col}'.")

    point_gdf["row"] = np.floor(
        point_gdf.geometry.y / cell_size_m
    ).astype("int64")
    point_gdf["col"] = np.floor(
        point_gdf.geometry.x / cell_size_m
    ).astype("int64")
    aggregated = (
        point_gdf.groupby(["row", "col"], as_index=False)[value_col]
        .mean()
    )
    result = grid.merge(
        aggregated,
        on=["row", "col"],
        how="left",
        validate="one_to_one",
    )
    if result[value_col].notna().sum() == 0:
        raise ValueError(f"No '{value_col}' points overlap the analysis grid.")
    return result


def points_to_native_gdf(
    df: pd.DataFrame,
    lon_col: str = "lon",
    lat_col: str = "lat",
    crs: str = "EPSG:4326",
) -> gpd.GeoDataFrame:
  """Create a GeoDataFrame preserving native point locations without 1 km boxes."""
  if df.empty:
    return gpd.GeoDataFrame(df.copy(), geometry=[], crs=crs)

  geometry = gpd.points_from_xy(df[lon_col], df[lat_col])
  return gpd.GeoDataFrame(df.copy(), geometry=geometry, crs=crs)