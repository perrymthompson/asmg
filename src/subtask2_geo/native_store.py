"""Manage local native-resolution data copies and rerun/refresh metadata."""

from datetime import datetime, timezone
import json
from pathlib import Path
import geopandas as gpd
import pandas as pd


class NativeDataStore:
  """Stores each dataset at its native resolution locally with refresh tracking."""

  def __init__(self, cache_dir: str | Path = "data/native_cache") -> None:
    self.cache_dir = Path(cache_dir)
    self.cache_dir.mkdir(parents=True, exist_ok=True)
    self.manifest_path = self.cache_dir / "manifest.json"

  def _load_manifest(self) -> dict:
    if not self.manifest_path.exists():
      return {}
    return json.loads(self.manifest_path.read_text(encoding="utf-8"))

  def _save_manifest(self, manifest: dict) -> None:
    self.manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )

  def data_file(self, dataset_name: str, spatial: bool = False) -> Path:
    ext = ".parquet" if spatial else ".parquet"
    suffix = "_gdf" if spatial else "_df"
    return self.cache_dir / f"{dataset_name}{suffix}{ext}"

  def exists(self, dataset_name: str, spatial: bool = False) -> bool:
    return self.data_file(dataset_name, spatial=spatial).exists()

  def get_metadata(self, dataset_name: str) -> dict:
    """Return manifest metadata for a cached dataset."""
    manifest = self._load_manifest()
    if dataset_name not in manifest:
      raise KeyError(f"No cache manifest entry for '{dataset_name}'.")
    return manifest[dataset_name]

  def save_df(
      self,
      dataset_name: str,
      df: pd.DataFrame,
      source_info: dict | None = None,
  ) -> Path:
    path = self.data_file(dataset_name, spatial=False)
    df.to_parquet(path, index=False)

    manifest = self._load_manifest()
    manifest[dataset_name] = {
        "type": "dataframe",
        "rows": len(df),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "path": str(path),
        "source": source_info or {},
    }
    self._save_manifest(manifest)
    return path.resolve()

  def load_df(self, dataset_name: str) -> pd.DataFrame:
    path = self.data_file(dataset_name, spatial=False)
    if not path.exists():
      raise FileNotFoundError(f"Cached dataset '{dataset_name}' not found.")
    return pd.read_parquet(path)

  def save_gdf(
      self,
      dataset_name: str,
      gdf: gpd.GeoDataFrame,
      source_info: dict | None = None,
  ) -> Path:
    path = self.data_file(dataset_name, spatial=True)
    gdf.to_parquet(path, index=False)

    manifest = self._load_manifest()
    manifest[dataset_name] = {
        "type": "geodataframe",
        "rows": len(gdf),
        "crs": str(gdf.crs),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "path": str(path),
        "source": source_info or {},
    }
    self._save_manifest(manifest)
    return path.resolve()

  def load_gdf(self, dataset_name: str) -> gpd.GeoDataFrame:
    path = self.data_file(dataset_name, spatial=True)
    if not path.exists():
      raise FileNotFoundError(f"Cached geodataset '{dataset_name}' not found.")
    return gpd.read_parquet(path)