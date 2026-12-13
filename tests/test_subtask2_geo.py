import base64
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_bounds, from_origin
from rasterio.warp import reproject
from shapely.geometry import box
from pyproj import Transformer
from rasterio.transform import rowcol

from src.subtask2_geo.grid_builder import (
    aggregate_points_to_grid,
    build_analysis_grid,
    points_to_native_gdf,
)
from src.subtask2_geo.aligned_store import (
    aligned_grid_dir,
    aligned_grid_is_current,
    load_aligned_grid,
    save_aligned_grid,
    sha256_file,
)
from src.subtask2_geo.fetch_hrea import (
    _list_tifs_from_s3_prefix,
    cache_hrea_cog,
    stream_hrea_bbox_to_df,
)
from src.subtask2_geo.map_builder import (
    _rgba_png_data_uri,
    build_aligned_impact_map,
    build_regional_raster_map,
)
from src.subtask2_geo.regional_pipeline import (
    COUNTRIES,
    _aligned_inputs_are_current,
    _create_country_grid,
    _select_regional_boundaries,
    select_common_hrea_static_assets,
    select_latest_common_hrea_year,
)
from src.subtask2_geo.scoring import (
    LAYER_CONFIG,
    REGIONAL_REFERENCE_BOUNDS,
    SCORING_COMPONENTS,
    add_normalized_score,
    compute_array_impact_score,
    compute_impact_score,
)
from src.subtask2_geo.solar_layer import (
    add_ghi_to_grid,
    find_country_ghi_raster,
    find_country_solar_raster,
    refresh_solar_source_manifest,
    sync_local_solar_sources,
)


class ImpactScoreTests(unittest.TestCase):
    def test_default_score_uses_light_need_column(self) -> None:
        df = pd.DataFrame(
            {
                "lightscore": [0.0, 0.5, 1.0],
                "score_solar_suitability": [1.0, 0.25, 0.0],
            }
        )

        result = compute_impact_score(df)

        self.assertEqual(result["score_light_need"].tolist(), [1.0, 0.5, 0.0])
        self.assertEqual(result["impact_score"].tolist(), [100.0, 35.36, 0.0])

    def test_constant_fully_lit_hrea_values_can_score_zero_need(self) -> None:
        result = compute_impact_score(
            pd.DataFrame(
                {
                    "lightscore": [1.0, 1.0],
                    "score_solar_suitability": [1.0, 0.5],
                }
            )
        )

        self.assertEqual(result["score_light_need"].tolist(), [0.0, 0.0])
        self.assertEqual(result["impact_score"].tolist(), [0.0, 0.0])

    def test_custom_weights_control_geometric_mean(self) -> None:
        df = pd.DataFrame(
            {
                "lightscore": [0.0, 0.75],
                "score_solar_suitability": [0.25, 1.0],
            }
        )

        result = compute_impact_score(
            df,
            weights={
                "score_light_need": 0.75,
                "score_solar_suitability": 0.25,
            },
        )

        self.assertEqual(result["impact_score"].tolist(), [70.71, 35.36])

    def test_missing_default_component_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Weight keys do not match"):
            compute_impact_score(pd.DataFrame({"lightscore": [0.0]}))

    def test_component_scores_must_be_between_zero_and_one(self) -> None:
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            compute_impact_score(
                pd.DataFrame(
                    {
                        "lightscore": [0.0],
                        "score_solar_suitability": [1.5],
                    }
                )
            )

    def test_solar_score_uses_same_reference_bounds_in_any_subset(self) -> None:
        values = pd.DataFrame({"ghi": [1800.0, 2200.0, 2500.0]})

        full = add_normalized_score(
            values,
            value_col="ghi",
            score_col="solar_score",
            reference_bounds=(2000.0, 2400.0),
            higher_is_better=True,
        )
        subset = add_normalized_score(
            values.iloc[[1]],
            value_col="ghi",
            score_col="solar_score",
            reference_bounds=(2000.0, 2400.0),
            higher_is_better=True,
        )

        self.assertEqual(full["solar_score"].tolist(), [0.0, 0.5, 1.0])
        self.assertEqual(subset["solar_score"].tolist(), [0.5])

    def test_unknown_weight_column_is_rejected(self) -> None:
        df = pd.DataFrame({"lightscore": [0.0, 1.0]})

        with self.assertRaisesRegex(ValueError, "do not match score columns"):
            compute_impact_score(df, weights={"light_need": 1.0})

    def test_negative_weight_is_rejected(self) -> None:
        df = pd.DataFrame({"lightscore": [0.0, 1.0]})

        with self.assertRaisesRegex(ValueError, "non-negative"):
            compute_impact_score(
                df,
                weights={"score_light_need": -1.0},
            )

    def test_new_layers_are_available_without_changing_default_score(self) -> None:
        self.assertIn("rade9lnmu", LAYER_CONFIG)
        self.assertIn("pvout_kwh_kwp_year", LAYER_CONFIG)
        self.assertIn("pvout_kwh_kwp_month_12", LAYER_CONFIG)
        self.assertEqual(
            {component["layer"] for component in SCORING_COMPONENTS.values()},
            set(LAYER_CONFIG),
        )

        raw_layers = {
            layer: np.asarray([0.5, 0.5], dtype="float32")
            for layer in LAYER_CONFIG
        }
        raw_layers["lightscore"] = np.asarray([0.0, 0.5], dtype="float32")
        raw_layers["ghi_kwh_m2_year"] = np.asarray(
            [2401.154, 2200.0],
            dtype="float32",
        )
        scores, impact = compute_array_impact_score(
            raw_layers
        )

        self.assertEqual(
            set(scores),
            {
                name
                for name, component in SCORING_COMPONENTS.items()
                if component["bounds"] is not None
            },
        )
        self.assertEqual(impact[0], 100.0)

    def test_all_monotonic_score_components_have_fixed_bounds(self) -> None:
        for component in SCORING_COMPONENTS.values():
            if component["layer"] == "opta_degrees":
                self.assertIsNone(component["bounds"])
                self.assertIsNone(component["higher_is_better"])
                continue
            self.assertIn(component["layer"], REGIONAL_REFERENCE_BOUNDS)
            self.assertIsNotNone(component["bounds"])
            self.assertIn(component["higher_is_better"], (True, False))

    def test_optional_layer_can_be_enabled_with_fixed_bounds(self) -> None:
        components = {
            name: dict(component)
            for name, component in SCORING_COMPONENTS.items()
        }
        components["score_pvout_suitability"]["weight"] = 0.5
        raw_layers = {
            layer: np.asarray([0.5], dtype="float32")
            for layer in LAYER_CONFIG
        }
        raw_layers["ghi_kwh_m2_year"] = np.asarray([2200.0], dtype="float32")
        raw_layers["pvout_kwh_kwp_year"] = np.asarray(
            [REGIONAL_REFERENCE_BOUNDS["pvout_kwh_kwp_year"][1]],
            dtype="float32",
        )

        scores, impact = compute_array_impact_score(
            raw_layers,
            components=components,
        )

        self.assertAlmostEqual(
            float(scores["score_pvout_suitability"][0]),
            1.0,
            places=6,
        )
        self.assertTrue(np.isfinite(impact[0]))
        self.assertGreater(impact[0], 0.0)

    def test_optional_layer_requires_reference_bounds_before_weighting(self) -> None:
        components = {
            name: dict(component)
            for name, component in SCORING_COMPONENTS.items()
        }
        components["score_pvout_suitability"]["bounds"] = None
        components["score_pvout_suitability"]["weight"] = 0.25

        with self.assertRaisesRegex(ValueError, "Set fixed reference bounds"):
            compute_array_impact_score(
                {
                    "lightscore": np.asarray([0.0], dtype="float32"),
                    "ghi_kwh_m2_year": np.asarray([2400.0], dtype="float32"),
                    "pvout_kwh_kwp_year": np.asarray([1900.0], dtype="float32"),
                },
                components=components,
            )


class NativeGeometryTests(unittest.TestCase):
    def test_analysis_grid_uses_aligned_one_kilometre_cells(self) -> None:
        grid = build_analysis_grid((44.0, 9.5, 44.01, 9.51))

        self.assertEqual(grid.crs.to_epsg(), 6933)
        for geometry in grid.geometry:
            left, bottom, right, top = geometry.bounds
            self.assertAlmostEqual(right - left, 1000.0)
            self.assertAlmostEqual(top - bottom, 1000.0)
            self.assertAlmostEqual(left % 1000.0, 0.0)
            self.assertAlmostEqual(bottom % 1000.0, 0.0)
        self.assertEqual(grid["grid_id"].nunique(), len(grid))

    def test_analysis_grid_rejects_non_positive_cell_size(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive finite"):
            build_analysis_grid((44.0, 9.5, 44.01, 9.51), cell_size_m=0)

    def test_points_keep_coordinates_and_declared_crs(self) -> None:
        df = pd.DataFrame({"lon": [44.0], "lat": [9.5]})

        result = points_to_native_gdf(df)

        self.assertEqual(result.crs.to_epsg(), 4326)
        self.assertEqual(result.geometry.iloc[0].x, 44.0)
        self.assertEqual(result.geometry.iloc[0].y, 9.5)

    def test_empty_points_keep_declared_crs(self) -> None:
        df = pd.DataFrame(columns=["lon", "lat"])

        result = points_to_native_gdf(df)

        self.assertTrue(result.empty)
        self.assertEqual(result.crs.to_epsg(), 4326)


class AlignedGridStoreTests(unittest.TestCase):
    def test_map_reads_saved_aligned_file(self) -> None:
        grid = build_analysis_grid((44.0, 9.5, 44.01, 9.51))
        grid["lightscore"] = 1.0
        grid["score_light_need"] = 0.0
        grid["ghi_kwh_m2_year"] = 2400.0
        grid["score_solar_suitability"] = 1.0
        grid["impact_score"] = 50.0

        with tempfile.TemporaryDirectory() as temp_dir:
            path = save_aligned_grid(
                grid,
                root=Path(temp_dir) / "aligned",
                region="hargeisa_pilot",
                cell_size_m=1000.0,
                sources={"ghi": {"sha256": "test-hash"}},
            )
            aligned_dir = aligned_grid_dir(
                Path(temp_dir) / "aligned",
                region="hargeisa_pilot",
                crs="EPSG:6933",
                cell_size_m=1000.0,
            )
            loaded = load_aligned_grid(path)
            self.assertTrue(
                aligned_grid_is_current(
                    path,
                    cell_size_m=1000.0,
                    sources={"ghi": {"sha256": "test-hash"}},
                )
            )
            self.assertEqual(len(loaded), len(grid))
            self.assertTrue((aligned_dir / "grid_spec.json").is_file())
            self.assertTrue((aligned_dir / "manifest.json").is_file())

            map_path = build_aligned_impact_map(
                path,
                output_html=Path(temp_dir) / "map.html",
            )
            self.assertTrue(map_path.is_file())
            html = map_path.read_text(encoding="utf-8")
            self.assertIn("Solar suitability (from annual GHI)", html)
            self.assertIn("fixed Global Solar Atlas GHI reference", html)
            self.assertIn("score_light_need", html)

    def test_native_points_are_averaged_by_grid_cell(self) -> None:
        grid = build_analysis_grid((44.0, 9.5, 44.01, 9.51))
        points = pd.DataFrame(
            {
                "lon": [44.001, 44.002],
                "lat": [9.501, 9.502],
                "lightscore": [0.2, 0.4],
            }
        )

        result = aggregate_points_to_grid(
            grid,
            points,
            value_col="lightscore",
            cell_size_m=1000.0,
        )

        valid = result["lightscore"].dropna()
        self.assertEqual(len(valid), 1)
        self.assertAlmostEqual(float(valid.iloc[0]), 0.3)


class SolarLayerTests(unittest.TestCase):
    def test_missing_south_sudan_ghi_is_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(
                FileNotFoundError,
                "No GHI GeoTIFF found for South Sudan",
            ):
                find_country_ghi_raster(temp_dir, "SSD")

    def test_south_sudan_solar_source_accepts_hyphenated_country_folder(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            country_dir = (
                Path(temp_dir)
                / "South-Sudan_GISdata_LTAy_GlobalSolarAtlas-v2"
            )
            country_dir.mkdir()
            source_path = country_dir / "GHI.tif"
            source_path.write_bytes(b"south-sudan-ghi")

            self.assertEqual(
                find_country_ghi_raster(temp_dir, "SSD"),
                source_path,
            )

    def test_solar_source_cache_preserves_files_and_writes_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source_dir = Path(temp_dir) / "provider_files"
            source_country = source_dir / "Somalia_GISdata_v2"
            source_country.mkdir(parents=True)
            source_file = source_country / "GHI.tif"
            source_file.write_bytes(b"unchanged-source")
            cache_dir = Path(temp_dir) / "native_cache" / "sources"

            sync_local_solar_sources(source_dir, cache_dir)

            cached_file = cache_dir / "Somalia_GISdata_v2" / "GHI.tif"
            self.assertEqual(cached_file.read_bytes(), b"unchanged-source")
            manifest = json.loads(
                (cache_dir / "source_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(manifest["file_count"], 1)
            self.assertEqual(
                manifest["files"][0]["path"],
                str(Path("Somalia_GISdata_v2") / "GHI.tif"),
            )

    def test_solar_manifest_can_be_refreshed_from_native_cache(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_dir = Path(temp_dir) / "native_cache"
            source_file = (
                cache_dir / "South-Sudan_GISdata_v2" / "GHI.tif"
            )
            source_file.parent.mkdir(parents=True)
            source_file.write_bytes(b"south-sudan-ghi")

            refresh_solar_source_manifest(cache_dir)

            manifest = json.loads(
                (cache_dir / "source_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(manifest["file_count"], 1)
            self.assertEqual(
                manifest["files"][0]["path"],
                str(Path("South-Sudan_GISdata_v2") / "GHI.tif"),
            )
            self.assertEqual(manifest["copied_from"], str(cache_dir))

    def test_solar_cache_skips_single_directory_extraction_wrapper(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source_dir = Path(temp_dir) / "provider_files"
            inner_dir = (
                source_dir
                / "South Sudan_GISdata_outer"
                / "South Sudan_GISdata_inner"
            )
            inner_dir.mkdir(parents=True)
            (inner_dir / "GHI.tif").write_bytes(b"south-sudan-ghi")
            cache_dir = Path(temp_dir) / "native_cache"

            sync_local_solar_sources(source_dir, cache_dir)

            expected = (
                cache_dir
                / "South Sudan_GISdata_inner"
                / "GHI.tif"
            )
            manifest = json.loads(
                (cache_dir / "source_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertTrue(expected.is_file())
            self.assertFalse(
                (cache_dir / "South Sudan_GISdata_outer").exists()
            )
            self.assertEqual(
                manifest["files"][0]["path"],
                str(Path("South Sudan_GISdata_inner") / "GHI.tif"),
            )

    def test_solar_ghi_is_averaged_to_analysis_grid(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            country_dir = (
                Path(temp_dir)
                / "Somalia_GISdata_LTAym_YearlyMonthlyTotals_GlobalSolarAtlas-v2_GEOTIFF"
                / "rasters"
            )
            country_dir.mkdir(parents=True)
            raster_path = country_dir / "GHI.tif"
            values = np.full((20, 20), 2000.0, dtype="float32")
            with rasterio.open(
                raster_path,
                "w",
                driver="GTiff",
                height=values.shape[0],
                width=values.shape[1],
                count=1,
                dtype=values.dtype,
                crs="EPSG:4326",
                transform=from_origin(44.0, 9.53, 0.0025, 0.0025),
                nodata=np.nan,
            ) as dataset:
                dataset.write(values, 1)

            source = find_country_ghi_raster(temp_dir, "SOM")
            grid = build_analysis_grid(
                (44.005, 9.505, 44.015, 9.515),
                cell_size_m=1000.0,
            )

            result = add_ghi_to_grid(grid, [source], cell_size_m=1000.0)

        self.assertIn("ghi_kwh_m2_year", result.columns)
        self.assertTrue(
            np.allclose(result["ghi_kwh_m2_year"].to_numpy(), 2000.0)
        )

    def test_solar_ghi_aggregation_respects_finite_source_nodata(self) -> None:
        grid = build_analysis_grid(
            (44.0, 9.5, 44.01, 9.51),
            cell_size_m=1000.0,
        )
        left, bottom, right, top = grid.geometry.iloc[0].bounds
        nodata = np.finfo("float32").tiny
        values = np.asarray(
            [[2000.0, nodata], [2000.0, nodata]],
            dtype="float32",
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            raster_path = Path(temp_dir) / "ghi_nodata.tif"
            with rasterio.open(
                raster_path,
                "w",
                driver="GTiff",
                height=2,
                width=2,
                count=1,
                dtype=values.dtype,
                crs=grid.crs,
                transform=from_origin(
                    left,
                    top,
                    (right - left) / 2,
                    (top - bottom) / 2,
                ),
                nodata=nodata,
            ) as dataset:
                dataset.write(values, 1)

            result = add_ghi_to_grid(
                grid,
                [raster_path],
                cell_size_m=1000.0,
            )

        self.assertAlmostEqual(
            float(result.loc[0, "ghi_kwh_m2_year"]),
            2000.0,
        )

    def test_solar_layer_lookup_finds_monthly_pvout(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            country_dir = Path(temp_dir) / "Somalia_GISdata_v2" / "monthly"
            country_dir.mkdir(parents=True)
            source_path = country_dir / "PVOUT_01.tif"
            source_path.write_bytes(b"monthly-pvout")

            found = find_country_solar_raster(
                temp_dir,
                "SOM",
                "PVOUT_01",
            )

        self.assertEqual(found, source_path)


class RegionalRasterTests(unittest.TestCase):
    def test_cache_manifest_compares_json_tuple_bounds_consistently(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            raster_path = Path(temp_dir) / "layers.tif"
            manifest_path = Path(temp_dir) / "manifest.json"
            raster_path.write_bytes(b"aligned-raster")
            inputs = {"score_configuration": {"bounds": (0.0, 1.0)}}
            manifest_path.write_text(
                json.dumps(
                    {
                        "inputs": {
                            "score_configuration": {
                                "bounds": [0.0, 1.0]
                            }
                        },
                        "raster_sha256": sha256_file(raster_path),
                    }
                ),
                encoding="utf-8",
            )

            current = _aligned_inputs_are_current(
                raster_path,
                manifest_path,
                inputs,
            )

        self.assertTrue(current)

    def test_somaliland_is_included_in_somalia_data_mask(self) -> None:
        rows = [
            ("Djibouti", "DJI", box(41.0, 10.0, 42.0, 11.0)),
            ("Eritrea", "ERI", box(38.0, 13.0, 39.0, 14.0)),
            ("Ethiopia", "ETH", box(35.0, 5.0, 36.0, 6.0)),
            ("Somalia", "SOM", box(46.0, 0.0, 47.0, 1.0)),
            ("Sudan", "SDN", box(30.0, 10.0, 31.0, 11.0)),
            ("South Sudan", "SSD", box(28.0, 4.0, 29.0, 5.0)),
            ("Somaliland", "-99", box(43.0, 8.0, 45.0, 11.0)),
        ]
        boundaries = gpd.GeoDataFrame(
            {
                "ADMIN": [row[0] for row in rows],
                "ISO_A3": [row[1] for row in rows],
            },
            geometry=[row[2] for row in rows],
            crs="EPSG:4326",
        )

        selected = _select_regional_boundaries(boundaries)
        country_ids, grid_transform, _, _ = _create_country_grid(
            selected,
            cell_size_m=1000.0,
        )
        x, y = Transformer.from_crs(
            "EPSG:4326",
            "EPSG:6933",
            always_xy=True,
        ).transform(44.06, 9.56)
        grid_row, grid_col = rowcol(grid_transform, x, y)

        self.assertIn("SOM", selected["ISO_A3"].values)
        self.assertIn(
            "Somaliland (data assigned to Somalia)",
            selected["ADMIN"].values,
        )
        self.assertNotEqual(country_ids[grid_row, grid_col], 0)

    def test_selects_latest_common_hrea_year(self) -> None:
        assets = {
            code: [
                {"item_id": f"{code}_set_lightscore_2019"},
                {"item_id": f"{code}_set_lightscore_2020"},
            ]
            for code in COUNTRIES
        }

        year, selected = select_latest_common_hrea_year(assets)

        self.assertEqual(year, 2020)
        self.assertEqual(
            {asset["item_id"] for asset in selected.values()},
            {f"{code}_set_lightscore_2020" for code in COUNTRIES},
        )

    def test_selects_requested_radiance_year_for_all_countries(self) -> None:
        assets = {
            code: [
                {"item_id": f"{code}_rade9lnmu_2019"},
                {"item_id": f"{code}_rade9lnmu_2020"},
            ]
            for code in COUNTRIES
        }

        year, selected = select_latest_common_hrea_year(
            assets,
            indicator="rade9lnmu",
            requested_year=2020,
        )

        self.assertEqual(year, 2020)
        self.assertEqual(
            {asset["item_id"] for asset in selected.values()},
            {f"{code}_rade9lnmu_2020" for code in COUNTRIES},
        )

    def test_selects_static_hrea_population_layer(self) -> None:
        assets = {
            code: [{"item_id": f"{code}_set_pop"}]
            for code in COUNTRIES
        }

        selected = select_common_hrea_static_assets(assets, "set_pop")

        self.assertEqual(
            {asset["item_id"] for asset in selected.values()},
            {f"{code}_set_pop" for code in COUNTRIES},
        )

    def test_rejects_missing_common_hrea_year(self) -> None:
        assets = {
            code: [{"item_id": f"{code}_set_lightscore_2019"}]
            for code in COUNTRIES
        }
        assets["SSD"] = [{"item_id": "SSD_set_lightscore_2020"}]

        with self.assertRaisesRegex(ValueError, "No HREA lightscore year"):
            select_latest_common_hrea_year(assets)

    def test_rgba_image_is_a_png_data_uri(self) -> None:
        encoded = _rgba_png_data_uri(
            np.asarray([[0.0, 100.0], [np.nan, 50.0]], dtype="float32")
        )

        self.assertTrue(encoded.startswith("data:image/png;base64,"))
        decoded = base64.b64decode(encoded.split(",", 1)[1])
        self.assertTrue(decoded.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_regional_map_uses_raster_overlay_and_country_boundaries(self) -> None:
        boundary = gpd.GeoDataFrame(
            {
                "ADMIN": ["Ethiopia"],
                "ISO_A3": ["ETH"],
            },
            geometry=[box(42.0, 8.0, 43.0, 9.0)],
            crs="EPSG:4326",
        )
        projected = boundary.to_crs("EPSG:6933")
        left, bottom, right, top = projected.total_bounds

        with tempfile.TemporaryDirectory() as temp_dir:
            raster_path = Path(temp_dir) / "regional_layers.tif"
            with rasterio.open(
                raster_path,
                "w",
                driver="GTiff",
                height=10,
                width=10,
                count=6,
                dtype="float32",
                crs="EPSG:6933",
                transform=from_bounds(left, bottom, right, top, 10, 10),
                nodata=-9999.0,
            ) as dataset:
                descriptions = [
                    "lightscore",
                    "rade9lnmu",
                    "ghi_kwh_m2_year",
                    "score_light_need",
                    "score_solar_suitability",
                    "impact_score",
                ]
                values_by_band = [0.5, 5.0, 2200.0, 0.5, 0.5, 50.0]
                for band, (description, value) in enumerate(
                    zip(descriptions, values_by_band),
                    start=1,
                ):
                    dataset.write(
                        np.full((10, 10), value, dtype="float32"),
                        band,
                    )
                    dataset.set_band_description(band, description)

            with patch(
                "src.subtask2_geo.map_builder.reproject",
                wraps=reproject,
            ) as warp:
                map_path = build_regional_raster_map(
                    raster_path,
                    boundary,
                    output_html=Path(temp_dir) / "regional.html",
                    max_image_dimension=64,
                    cell_size_m=1000.0,
                )
            html = map_path.read_text(encoding="utf-8")

        self.assertEqual(warp.call_count, 6)
        self.assertTrue(
            all(
                call.kwargs["dst_crs"] == "EPSG:3857"
                for call in warp.call_args_list
            )
        )
        self.assertIn("Impact priority", html)
        self.assertIn("Energy need score", html)
        self.assertIn("Solar suitability score (from GHI)", html)
        self.assertIn("Nighttime radiance", html)
        self.assertIn("Global horizontal irradiation", html)
        self.assertIn("Country boundaries", html)
        self.assertIn("data:image/png;base64,", html)
        self.assertIn("Ethiopia", html)


class HreaSourceCacheTests(unittest.TestCase):
    def test_s3_listing_follows_continuation_tokens(self) -> None:
        namespace = "http://s3.amazonaws.com/doc/2006-03-01/"
        first_page = MagicMock()
        first_page.__enter__.return_value = first_page
        first_page.read.return_value = (
            f'<ListBucketResult xmlns="{namespace}">'
            "<Contents><Key>first.tif</Key></Contents>"
            "<IsTruncated>true</IsTruncated>"
            "<NextContinuationToken>next +/token</NextContinuationToken>"
            "</ListBucketResult>"
        ).encode()
        second_page = MagicMock()
        second_page.__enter__.return_value = second_page
        second_page.read.return_value = (
            f'<ListBucketResult xmlns="{namespace}">'
            "<Contents><Key>second.tif</Key></Contents>"
            "<IsTruncated>false</IsTruncated>"
            "</ListBucketResult>"
        ).encode()

        with patch(
            "src.subtask2_geo.fetch_hrea.urllib.request.urlopen",
            side_effect=[first_page, second_page],
        ) as urlopen:
            assets = _list_tifs_from_s3_prefix("SSD")

        self.assertEqual(
            [asset["item_id"] for asset in assets],
            ["first", "second"],
        )
        second_url = urlopen.call_args_list[1].args[0]
        self.assertIn("continuation-token=next+%2B%2Ftoken", second_url)

    def test_http_cog_download_streams_and_hashes_chunks(self) -> None:
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_content.return_value = [b"first-", b"second"]

        with tempfile.TemporaryDirectory() as temp_dir:
            cache_path = Path(temp_dir) / "native_cache" / "source.tif"
            with patch(
                "src.subtask2_geo.fetch_hrea.requests.get",
                return_value=response,
            ) as get:
                cached = cache_hrea_cog(
                    "https://example.test/source.tif",
                    cache_path,
                )

            self.assertEqual(cache_path.read_bytes(), b"first-second")
            self.assertEqual(cached["size_bytes"], len(b"first-second"))
            get.assert_called_once_with(
                "https://example.test/source.tif",
                stream=True,
                timeout=(15, 60),
            )
        response.raise_for_status.assert_called_once()

    def test_raster_window_coarsens_by_mean(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            raster_path = Path(temp_dir) / "sample.tif"
            values = np.arange(16, dtype="float32").reshape(4, 4)
            with rasterio.open(
                raster_path,
                "w",
                driver="GTiff",
                height=4,
                width=4,
                count=1,
                dtype=values.dtype,
                crs="EPSG:4326",
                transform=from_origin(0.0, 4.0, 1.0, 1.0),
            ) as dataset:
                dataset.write(values, 1)

            result = stream_hrea_bbox_to_df(
                str(raster_path),
                bbox=(0.0, 0.0, 4.0, 4.0),
                coarsen_factor=2,
                value_col="lightscore",
            )

        self.assertEqual(len(result), 4)
        self.assertEqual(
            sorted(result["lightscore"].tolist()),
            [2.5, 4.5, 10.5, 12.5],
        )

    def test_cog_cache_is_unchanged_until_refresh(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source_path = Path(temp_dir) / "remote_source.tif"
            source_path.write_bytes(b"first-version")
            cache_path = Path(temp_dir) / "native_cache" / "source.tif"

            first = cache_hrea_cog(source_path.as_uri(), cache_path)
            source_path.write_bytes(b"updated-version")
            unchanged = cache_hrea_cog(source_path.as_uri(), cache_path)
            refreshed = cache_hrea_cog(
                source_path.as_uri(),
                cache_path,
                refresh=True,
            )

        self.assertEqual(first["sha256"], unchanged["sha256"])
        self.assertNotEqual(unchanged["sha256"], refreshed["sha256"])
        self.assertEqual(refreshed["size_bytes"], len(b"updated-version"))


if __name__ == "__main__":
    unittest.main()
