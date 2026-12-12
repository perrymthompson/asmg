"""Render scored observations and optional solar layers to a Folium map."""

import base64
import math
from pathlib import Path
import struct
import zlib

from branca.colormap import LinearColormap
import folium
import geopandas as gpd
import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject

from src.subtask2_geo.aligned_store import load_aligned_grid
from src.subtask2_geo.scoring import LAYER_CONFIG, SCORING_COMPONENTS


def build_native_impact_map(
    gdf: gpd.GeoDataFrame,
    output_html: str | Path = "outputs/impact_map_native.html",
    score_col: str = "impact_score",
    score_caption: str | None = None,
    tooltip_cols: list[str] | None = None,
    max_points: int = 10000,
    solar_grid: gpd.GeoDataFrame | None = None,
    solar_col: str = "ghi_kwh_m2_year",
    solar_caption: str | None = None,
    solar_tooltip_cols: list[str] | None = None,
) -> Path:
  """Plot scored points or grid cells and an optional annual GHI overlay."""
  if gdf.empty:
    raise ValueError("Cannot build map from an empty GeoDataFrame.")

  gdf_wgs84 = gdf.to_crs("EPSG:4326").copy()
  if len(gdf_wgs84) > max_points:
    raise ValueError(
        f"Map has {len(gdf_wgs84)} features; maximum is {max_points}. "
        "Use a smaller extent or a tiled raster renderer."
    )

  bounds = gdf_wgs84.total_bounds
  center_lat = (bounds[1] + bounds[3]) / 2.0
  center_lon = (bounds[0] + bounds[2]) / 2.0

  m = folium.Map(
      location=[center_lat, center_lon],
      zoom_start=11,
      tiles=None,
  )

  folium.TileLayer(
      tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
      attr="Esri",
      name="Esri Satellite",
      overlay=False,
      control=True,
  ).add_to(m)

  folium.TileLayer(
      tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
      attr="Esri",
      name="Esri Street Map",
      overlay=False,
      control=True,
  ).add_to(m)

  if solar_grid is not None:
    if solar_col not in solar_grid.columns:
      raise ValueError(f"Solar grid is missing column '{solar_col}'.")
    solar_wgs84 = solar_grid.to_crs("EPSG:4326")
    solar_wgs84 = solar_wgs84[solar_wgs84[solar_col].notna()].copy()
    if solar_wgs84.empty:
      raise ValueError("Solar grid has no valid values to display.")

    if solar_col == "score_solar_suitability":
      solar_min, solar_max = 0.0, 1.0
    else:
      solar_min = float(solar_wgs84[solar_col].min())
      solar_max = float(solar_wgs84[solar_col].max())
    if solar_min == solar_max:
      solar_max = solar_min + 1.0
    solar_colormap = LinearColormap(
        colors=["#ffffcc", "#a1dab4", "#41b6c4", "#2c7fb8", "#253494"],
        vmin=solar_min,
        vmax=solar_max,
        caption=solar_caption
        or (
            "Annual GHI (kWh/m²/year; long-term average) | "
            "Global Solar Atlas v2 / Solargis, CC BY 4.0"
        ),
    )

    def solar_style(feature: dict) -> dict:
      value = feature["properties"].get(solar_col)
      return {
          "fillColor": solar_colormap(float(value)) if value is not None else "#cccccc",
          "color": "#444444",
          "weight": 0.3,
          "fillOpacity": 0.65,
      }

    solar_layer = folium.FeatureGroup(
        name=(
            "Solar suitability (from annual GHI)"
            if solar_col == "score_solar_suitability"
            else "Solar irradiation (annual GHI)"
        ),
        show=False,
    )
    if solar_tooltip_cols is None:
      solar_tooltip_cols = [solar_col]
    solar_tooltip_cols = [
        column
        for column in solar_tooltip_cols
        if column in solar_wgs84.columns
    ]
    folium.GeoJson(
        solar_wgs84.to_json(),
        style_function=solar_style,
        tooltip=folium.GeoJsonTooltip(
            fields=solar_tooltip_cols,
            localize=True,
        ),
    ).add_to(solar_layer)
    solar_layer.add_to(m)
    solar_colormap.add_to(m)

  if tooltip_cols is None:
    tooltip_cols = [
        c
        for c in [
            "lat",
            "lon",
            "lightscore",
            "score_light_need",
            "score_solar_suitability",
            score_col,
        ]
        if c in gdf_wgs84.columns
    ]

  for col in tooltip_cols:
    if col in gdf_wgs84.columns and gdf_wgs84[col].dtype.kind in "f":
      gdf_wgs84[col] = gdf_wgs84[col].round(4)

  score_values = gdf_wgs84[score_col].dropna()
  if score_values.empty:
    raise ValueError(f"Map has no valid values in '{score_col}'.")
  if score_col == "impact_score":
    vmin, vmax = 0.0, 100.0
  else:
    vmin = float(score_values.min())
    vmax = float(score_values.max())
    if vmin == vmax:
      vmax = vmin + 1.0

  colormap = LinearColormap(
      colors=["#ffffb2", "#fecc5c", "#fd8d3c", "#f03b20", "#bd0026"],
      vmin=vmin,
      vmax=vmax,
      caption=score_caption or f"{score_col} (0-100)",
  )

  if gdf_wgs84.geometry.geom_type.isin(["Polygon", "MultiPolygon"]).all():
    scored_grid = gdf_wgs84[gdf_wgs84[score_col].notna()].copy()

    def impact_style(feature: dict) -> dict:
      value = feature["properties"].get(score_col)
      return {
          "fillColor": colormap(float(value)) if value is not None else "#cccccc",
          "color": "#444444",
          "weight": 0.3,
          "fillOpacity": 0.7,
      }

    impact_layer = folium.FeatureGroup(name="Impact score", show=True)
    folium.GeoJson(
        scored_grid.to_json(),
        style_function=impact_style,
        tooltip=folium.GeoJsonTooltip(
            fields=[col for col in tooltip_cols if col in scored_grid.columns],
            localize=True,
        ),
    ).add_to(impact_layer)
    impact_layer.add_to(m)
  else:
    fg = folium.FeatureGroup(name="Native Observations")
    for row in gdf_wgs84.itertuples():
      pt = row.geometry
      if pt is None or pt.is_empty:
        continue
      val = getattr(row, score_col, None)
      color = colormap(float(val)) if val is not None else "#cccccc"
      tooltip_html = "<br>".join(
          f"<b>{col}</b>: {getattr(row, col)}"
          for col in tooltip_cols
          if hasattr(row, col)
      )
      folium.CircleMarker(
          location=[pt.y, pt.x],
          radius=4,
          color="#222222",
          weight=0.5,
          fill=True,
          fill_color=color,
          fill_opacity=0.8,
          tooltip=tooltip_html,
      ).add_to(fg)
    fg.add_to(m)

  colormap.add_to(m)
  folium.LayerControl().add_to(m)

  out_path = Path(output_html)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  m.save(str(out_path))
  return out_path.resolve()


def build_aligned_impact_map(
    aligned_path: str | Path,
    output_html: str | Path = "outputs/impact_map_native.html",
    score_col: str = "impact_score",
    score_caption: str = (
        "Provisional impact priority (equal-weight need and solar suitability; 0-100)"
    ),
    max_cells: int = 10000,
) -> Path:
  """Read aligned local data and render it without fetching source datasets."""
  aligned_grid = load_aligned_grid(aligned_path)
  tooltip_cols = [
      column
      for column in [
          "grid_id",
          "lightscore",
          "score_light_need",
          "ghi_kwh_m2_year",
          "score_solar_suitability",
          score_col,
      ]
      if column in aligned_grid.columns
  ]
  solar_col = (
      "score_solar_suitability"
      if "score_solar_suitability" in aligned_grid.columns
      else "ghi_kwh_m2_year"
  )
  return build_native_impact_map(
      aligned_grid,
      output_html=output_html,
      score_col=score_col,
      score_caption=score_caption,
      tooltip_cols=tooltip_cols,
      max_points=max_cells,
      solar_grid=aligned_grid,
      solar_col=solar_col,
      solar_caption=(
          "Solar suitability (0-1; fixed Global Solar Atlas GHI reference)"
          if solar_col == "score_solar_suitability"
          else None
      ),
      solar_tooltip_cols=[
          column
          for column in ["ghi_kwh_m2_year", "score_solar_suitability"]
          if column in aligned_grid.columns
      ],
  )


def _rgba_png_data_uri(scores: np.ndarray) -> str:
  """Encode a 0-100 score array as a transparent PNG data URI."""
  if scores.ndim != 2 or scores.size == 0:
    raise ValueError("Score image must be a non-empty 2D array.")

  color_stops = np.asarray(
      [
          [44, 123, 182],
          [171, 217, 233],
          [255, 255, 191],
          [253, 174, 97],
          [215, 25, 28],
      ],
      dtype="float32",
  )
  valid = np.isfinite(scores)
  normalized = np.clip(
      np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0),
      0.0,
      100.0,
  )
  palette_positions = np.linspace(0.0, len(color_stops) - 1, 101)
  palette_indexes = np.floor(palette_positions).astype("int16")
  palette_upper = np.minimum(palette_indexes + 1, len(color_stops) - 1)
  palette_fraction = (palette_positions - palette_indexes)[:, np.newaxis]
  palette = np.rint(
      color_stops[palette_indexes] * (1.0 - palette_fraction)
      + color_stops[palette_upper] * palette_fraction
  ).astype("uint8")
  pixels = np.rint(normalized).astype("uint8")
  pixels[~valid] = 101

  height, width = scores.shape
  raw = b"".join(b"\x00" + pixels[row].tobytes() for row in range(height))

  def chunk(kind: bytes, content: bytes) -> bytes:
    return (
        struct.pack(">I", len(content))
        + kind
        + content
        + struct.pack(">I", zlib.crc32(kind + content) & 0xFFFFFFFF)
    )

  png = (
      b"\x89PNG\r\n\x1a\n"
      + chunk(
          b"IHDR",
          struct.pack(">IIBBBBB", width, height, 8, 3, 0, 0, 0),
      )
      + chunk(b"PLTE", palette.tobytes() + b"\x00\x00\x00")
      + chunk(b"tRNS", bytes([185] * 101 + [0]))
      + chunk(b"IDAT", zlib.compress(raw, level=6))
      + chunk(b"IEND", b"")
  )
  return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def build_regional_raster_map(
    raster_path: str | Path,
    boundaries: gpd.GeoDataFrame,
    output_html: str | Path = "outputs/impact_map_horn_sudan.html",
    max_image_dimension: int = 1100,
    cell_size_m: float = 1000.0,
) -> Path:
  """Render the regional impact raster and country outlines without cell vectors."""
  if boundaries.empty:
    raise ValueError("Regional map requires country boundaries.")
  if (
      max_image_dimension <= 0
      or not math.isfinite(cell_size_m)
      or cell_size_m <= 0
  ):
    raise ValueError("Image dimension and cell size must be positive.")
  if not {"ADMIN", "ISO_A3", "geometry"}.issubset(boundaries.columns):
    raise ValueError("Boundaries must contain ADMIN, ISO_A3, and geometry.")

  boundary_wgs84 = boundaries.to_crs("EPSG:4326")
  west, south, east, north = boundary_wgs84.total_bounds
  if not all(math.isfinite(value) for value in (west, south, east, north)):
    raise ValueError("Regional boundary bounds must be finite.")

  boundary_webmercator = boundary_wgs84.to_crs("EPSG:3857")
  west_m, south_m, east_m, north_m = boundary_webmercator.total_bounds
  center_lat = (south + north) / 2.0
  width = max(
      1,
      math.ceil((east_m - west_m) / cell_size_m),
  )
  height = max(
      1,
      math.ceil((north_m - south_m) / cell_size_m),
  )
  scale = min(1.0, max_image_dimension / max(width, height))
  width = max(1, int(width * scale))
  height = max(1, int(height * scale))
  display_transform = from_bounds(
      west_m,
      south_m,
      east_m,
      north_m,
      width,
      height,
  )
  to_wgs84 = Transformer.from_crs(
      "EPSG:3857",
      "EPSG:4326",
      always_xy=True,
  )
  west_overlay, south_overlay = to_wgs84.transform(west_m, south_m)
  east_overlay, north_overlay = to_wgs84.transform(east_m, north_m)
  with rasterio.open(raster_path) as source:
    if source.count < 2 or source.crs is None or source.nodata is None:
      raise ValueError(
          "Regional layer raster must have multiple bands, CRS, and nodata."
      )
    descriptions = source.descriptions
    if not descriptions or any(not name for name in descriptions):
      raise ValueError("Every regional raster band must have a layer name.")
    if "impact_score" not in descriptions:
      raise ValueError("Regional layer raster is missing the impact_score band.")
    display_images = []
    for band, layer_name in enumerate(descriptions, start=1):
      scores = np.full((height, width), np.nan, dtype="float32")
      reproject(
          source=rasterio.band(source, band),
          destination=scores,
          src_transform=source.transform,
          src_crs=source.crs,
          src_nodata=source.nodata,
          dst_transform=display_transform,
          dst_crs="EPSG:3857",
          dst_nodata=np.nan,
          resampling=Resampling.average,
      )
      valid = np.isfinite(scores)
      if not valid.any():
        continue
      if layer_name == "impact_score":
        name = "Impact priority"
        scores = np.clip(scores, 0.0, 100.0)
        show = True
      elif layer_name in SCORING_COMPONENTS:
        component = SCORING_COMPONENTS[layer_name]
        name = component["label"]
        scores = np.clip(scores * 100.0, 0.0, 100.0)
        show = False
      else:
        layer = LAYER_CONFIG.get(layer_name)
        if layer is None:
          name = layer_name.replace("_", " ")
          units = ""
        else:
          name = layer["label"]
          units = layer["units"]
        low, high = np.nanpercentile(scores[valid], [2.0, 98.0])
        if low == high:
          high = low + 1.0
        scores = np.clip((scores - low) / (high - low) * 100.0, 0.0, 100.0)
        name = f"{name} (display stretch {low:.3g}-{high:.3g} {units})".strip()
        show = False
      display_images.append((name, _rgba_png_data_uri(scores), show))
      del scores

  if not any(show for _, _, show in display_images):
    raise ValueError("Regional raster has no valid impact-score cells.")

  map_view = folium.Map(
      location=[center_lat, (west + east) / 2.0],
      zoom_start=4,
      tiles=None,
  )
  folium.TileLayer(
      tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
      attr="Esri",
      name="Esri Satellite",
      overlay=False,
      control=True,
  ).add_to(map_view)
  folium.TileLayer(
      tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
      attr="Esri",
      name="Esri Street Map",
      overlay=False,
      control=True,
  ).add_to(map_view)
  for index, (name, image_data, show) in enumerate(display_images):
    folium.raster_layers.ImageOverlay(
        image=image_data,
        bounds=[
            [south_overlay, west_overlay],
            [north_overlay, east_overlay],
        ],
        name=name,
        opacity=1.0,
        interactive=False,
        cross_origin=False,
        show=show,
        zindex=index + 1,
    ).add_to(map_view)
  folium.GeoJson(
      boundary_wgs84[["ADMIN", "ISO_A3", "geometry"]].to_json(),
      name="Country boundaries",
      style_function=lambda _feature: {
          "color": "#202020",
          "weight": 1.2,
          "fillOpacity": 0.0,
      },
      tooltip=folium.GeoJsonTooltip(fields=["ADMIN", "ISO_A3"]),
  ).add_to(map_view)
  LinearColormap(
      colors=["#2c7bb6", "#abd9e9", "#ffffbf", "#fdae61", "#d7191c"],
      vmin=0.0,
      vmax=100.0,
      caption=(
          "Score layers: 0-100. Raw-layer colours use the display stretch "
          "shown in each layer name; transparent means source data is missing."
      ),
  ).add_to(map_view)
  folium.LayerControl().add_to(map_view)
  map_view.fit_bounds([[south, west], [north, east]])

  out_path = Path(output_html)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  map_view.save(str(out_path))
  return out_path.resolve()