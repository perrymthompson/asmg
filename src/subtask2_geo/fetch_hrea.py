"""Coded with ❤️ by Gemini and the Africa Solar Micro-Grid Project Team 7. Created 12 December, 2026.

Cache HREA source rasters and extract nighttime electrification indicators.
"""

from contextlib import ExitStack
import hashlib
import logging
import math
import os
from pathlib import Path
from urllib.parse import urlencode, urlparse
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pystac
import rasterio
import requests
from affine import Affine
from rasterio.transform import xy
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds


STAC_ROOT_URL = (
    "https://globalnightlight.s3.amazonaws.com/HREAv1.1_COGs/catalog.json"
)
S3_BUCKET_URL = "https://globalnightlight.s3.amazonaws.com"
logger = logging.getLogger(__name__)


def cache_hrea_cog(
    cog_href: str,
    destination: str | Path,
    refresh: bool = False,
) -> dict:
    """Keep an unchanged local copy of an HREA COG and return its checksum."""
    path = Path(destination)
    if path.is_file() and not refresh:
        digest = hashlib.sha256()
        with path.open("rb") as cached_file:
            for chunk in iter(lambda: cached_file.read(1024 * 1024), b""):
                digest.update(chunk)
        return {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": digest.hexdigest(),
        }

    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".part")
    digest = hashlib.sha256()
    size_bytes = 0
    try:
        with ExitStack() as stack:
            if urlparse(cog_href).scheme == "file":
                local_path = Path(
                    urllib.request.url2pathname(urlparse(cog_href).path)
                )
                source = stack.enter_context(local_path.open("rb"))
                chunks = iter(lambda: source.read(1024 * 1024), b"")
            else:
                response = stack.enter_context(
                    requests.get(
                        cog_href,
                        stream=True,
                        timeout=(15, 60),
                    )
                )
                response.raise_for_status()
                chunks = response.iter_content(chunk_size=1024 * 1024)

            target = stack.enter_context(temp_path.open("wb"))
            for chunk in chunks:
                if not chunk:
                    continue
                target.write(chunk)
                digest.update(chunk)
                size_bytes += len(chunk)
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    return {
        "path": str(path),
        "size_bytes": size_bytes,
        "sha256": digest.hexdigest(),
    }


def _get_country_catalog(
    root: pystac.Catalog, iso3_code: str
) -> pystac.Catalog:
    """Find a country sub-catalog in the HREA STAC root catalog."""
    code = iso3_code.strip().upper()
    expected_id = f"{code}-catalog"

    child = root.get_child(expected_id)
    if child is not None:
        return child

    for link in root.get_child_links():
        href = (link.href or "").upper()
        if f"/{code}/" in href or href.startswith(f"./{code}/"):
            resolved = link.target
            if isinstance(resolved, pystac.Catalog):
                return resolved

    for c in root.get_children():
        if (c.id or "").upper().startswith(code):
            return c

    raise ValueError(f"Country code '{code}' not found in HREA STAC.")


def _list_tifs_from_s3_prefix(iso3_code: str) -> list[dict]:
    """Fallback: list HREA GeoTIFFs directly from S3 when STAC items break."""
    code = iso3_code.strip().upper()
    prefix = f"HREAv1.1_COGs/{code}/"
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    assets_found = []
    continuation_token = None
    while True:
        params = {"list-type": "2", "prefix": prefix}
        if continuation_token is not None:
            params["continuation-token"] = continuation_token
        list_url = f"{S3_BUCKET_URL}/?{urlencode(params)}"
        with urllib.request.urlopen(list_url, timeout=30) as resp:
            root_xml = ET.fromstring(resp.read())

        for contents in root_xml.findall("s3:Contents", ns):
            key_el = contents.find("s3:Key", ns)
            if key_el is None or not key_el.text:
                continue
            key = key_el.text
            if key.endswith(".tif"):
                filename = key.split("/")[-1]
                assets_found.append(
                    {
                        "item_id": filename.removesuffix(".tif"),
                        "asset_key": "cog",
                        "datetime": "unknown",
                        "href": f"{S3_BUCKET_URL}/{key}",
                    }
                )

        truncated = root_xml.findtext("s3:IsTruncated", "false", ns)
        if truncated.casefold() != "true":
            break
        continuation_token = root_xml.findtext(
            "s3:NextContinuationToken",
            namespaces=ns,
        )
        if not continuation_token:
            raise RuntimeError(
                f"Truncated S3 listing for {code} has no continuation token."
            )
    return assets_found


def list_country_indicators(iso3_code: str) -> list[dict]:
    """List available HREA COG assets for an ISO-3 country safely."""
    code = iso3_code.strip().upper()
    root = pystac.Catalog.from_file(STAC_ROOT_URL)
    country_cat = _get_country_catalog(root, code)

    assets_found = []
    had_broken_link = False

    # Walk direct items and child catalogs safely without letting one bad link abort
    for item_link in country_cat.get_item_links():
        try:
            item = item_link.target
            if not isinstance(item, pystac.Item):
                continue
            for asset_key, asset in item.assets.items():
                href = asset.href or ""
                if href.endswith(".tif"):
                    assets_found.append(
                        {
                            "item_id": item.id,
                            "asset_key": asset_key,
                            "datetime": str(item.datetime),
                            "href": href,
                        }
                    )
        except Exception:
            had_broken_link = True
            logger.warning(
                "Skipping unreadable HREA STAC item link %s.",
                item_link.href,
                exc_info=True,
            )
            continue

    # Some countries nest items inside a sub-catalog (e.g., ETH/ETH/catalog.json)
    for sub_cat in country_cat.get_children():
        try:
            for item_link in sub_cat.get_item_links():
                try:
                    item = item_link.target
                    if not isinstance(item, pystac.Item):
                        continue
                    for asset_key, asset in item.assets.items():
                        href = asset.href or ""
                        if href.endswith(".tif"):
                            assets_found.append(
                                {
                                    "item_id": item.id,
                                    "asset_key": asset_key,
                                    "datetime": str(item.datetime),
                                    "href": href,
                                }
                            )
                except Exception:
                    had_broken_link = True
                    logger.warning(
                        "Skipping unreadable HREA STAC item link %s.",
                        item_link.href,
                        exc_info=True,
                    )
                    continue
        except Exception:
            had_broken_link = True
            logger.warning(
                "Skipping unreadable HREA STAC child catalog %s.",
                sub_cat.id,
                exc_info=True,
            )
            continue

    # S3 provides a fallback for broken or incomplete STAC item links.
    if not assets_found or had_broken_link:
        logger.warning(
            "Using the HREA S3 listing fallback for %s after STAC lookup "
            "(broken_links=%s, assets_found=%d).",
            code,
            had_broken_link,
            len(assets_found),
        )
        s3_assets = _list_tifs_from_s3_prefix(code)
        if s3_assets:
            assets_by_href = {asset["href"]: asset for asset in assets_found}
            for asset in s3_assets:
                assets_by_href.setdefault(asset["href"], asset)
            return list(assets_by_href.values())

    return assets_found

def stream_hrea_bbox_to_df(
    cog_href: str,
    bbox: tuple[float, float, float, float],
    coarsen_factor: int = 4,
    value_col: str = "lightscore",
    keep_native_res: bool = False,
) -> pd.DataFrame:
    """Stream a bounding box from a remote HREA COG and aggregate to ~1 km.

    Args:
        cog_href: URL or local path to the Cloud-Optimized GeoTIFF.
        bbox: (min_lon, min_lat, max_lon, max_lat) in EPSG:4326.
        coarsen_factor: Pixel aggregation factor (4 x 250m ≈ 1 km).
        value_col: Output column name for the indicator.
        keep_native_res: Skip aggregation and retain the raster's native resolution.

    Returns:
        DataFrame with columns ['lat', 'lon', value_col].
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    raster_path = (
        f"/vsicurl/{cog_href}"
        if cog_href.startswith(("https://", "http://"))
        else cog_href
    )

    with rasterio.open(raster_path) as dataset:
        if dataset.crs is None:
            raise ValueError(f"Raster has no CRS: {cog_href}")

        source_bounds = transform_bounds(
            "EPSG:4326",
            dataset.crs,
            min_lon,
            min_lat,
            max_lon,
            max_lat,
            densify_pts=21,
        )
        window = from_bounds(*source_bounds, transform=dataset.transform)
        window = window.round_offsets(op=math.floor).round_lengths(op=math.ceil)
        window = window.intersection(
            Window(0, 0, dataset.width, dataset.height)
        )
        if window.width <= 0 or window.height <= 0:
            raise ValueError(f"Raster does not overlap requested bbox: {bbox}")

        values = dataset.read(1, window=window, masked=True)
        output_transform = dataset.window_transform(window)

        if not keep_native_res and coarsen_factor > 1:
            row_count = values.shape[0] // coarsen_factor
            col_count = values.shape[1] // coarsen_factor
            if row_count == 0 or col_count == 0:
                raise ValueError(
                    "Coarsening factor is larger than the clipped raster window."
                )
            values = values[
                : row_count * coarsen_factor,
                : col_count * coarsen_factor,
            ]
            values = np.ma.mean(
                values.reshape(
                    row_count,
                    coarsen_factor,
                    col_count,
                    coarsen_factor,
                ),
                axis=(1, 3),
            )
            output_transform = output_transform @ Affine.scale(
                coarsen_factor,
                coarsen_factor,
            )

        rows, cols = np.meshgrid(
            np.arange(values.shape[0]),
            np.arange(values.shape[1]),
            indexing="ij",
        )
        longitudes, latitudes = xy(
            output_transform,
            rows,
            cols,
            offset="center",
        )
        data = np.ma.asarray(values).astype("float64").filled(np.nan)

    df = pd.DataFrame(
        {
            "lat": np.asarray(latitudes).ravel(),
            "lon": np.asarray(longitudes).ravel(),
            value_col: data.ravel(),
        }
    )
    return df.dropna(subset=[value_col]).reset_index(drop=True)

if __name__ == "__main__":
    target_codes = ["ETH", "ERI", "DJI", "SOM", "SDN", "SSD"]

    for code in target_codes:
        try:
            layers = list_country_indicators(code)
            print(f"[{code}] Found {len(layers)} GeoTIFF assets.")
            for layer in layers[:3]:
                print(
                    f"    item={layer['item_id']} | key={layer['asset_key']} |"
                    f" href={layer['href']}"
                )
        except Exception as exc:
            print(f"[{code}] Error: {exc}")