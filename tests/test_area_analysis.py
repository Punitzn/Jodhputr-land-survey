"""Tests for dynamic geographical area calculation and polygon masking."""

import json
import numpy as np
import pyproj
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box
from shapely.ops import transform as shapely_transform

import config
from src.area_analysis import (
    AreaAnalysisError,
    SelectionOutsideBoundaryError,
    SelectionTooSmallError,
    analyze_polygon_area,
)


def _create_synthetic_study_and_raster(tmp_path):
    """Create a 10x10 (20m x 20m) raster (0.04 km^2) and matching study boundary."""
    # Place inside Jodhpur UTM Zone 43N
    west, north = 300000.0, 2910000.0
    pixel_size = 20.0
    tf = from_origin(west, north, pixel_size, pixel_size)

    # 10x10 = 100 pixels: 40 built-up (0), 30 vegetation (1), 20 barren (2), 5 water (3), 5 unknown (255)
    flat = np.array([0] * 40 + [1] * 30 + [2] * 20 + [3] * 5 + [config.NODATA_VALUE] * 5, dtype=np.uint8)
    arr = flat.reshape((10, 10))

    raster_path = tmp_path / "classified.tif"
    with rasterio.open(
        raster_path,
        "w",
        driver="GTiff",
        height=10,
        width=10,
        count=1,
        dtype="uint8",
        crs="EPSG:32643",
        transform=tf,
        nodata=config.NODATA_VALUE,
    ) as dst:
        dst.write(arr, 1)

    # Study boundary covering the entire 200m x 200m raster in EPSG:4326
    utm_box = box(west, north - 200.0, west + 200.0, north)
    to_wgs84 = pyproj.Transformer.from_crs("EPSG:32643", "EPSG:4326", always_xy=True)
    wgs84_box = shapely_transform(to_wgs84.transform, utm_box)

    boundary_path = tmp_path / "study.geojson"
    fc = {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "properties": {}, "geometry": json.loads(json.dumps(wgs84_box.__geo_interface__))}],
    }
    boundary_path.write_text(json.dumps(fc), encoding="utf-8")

    return raster_path, boundary_path, wgs84_box, (west, north, to_wgs84)


def test_10x10_raster_exact_area_and_percentages(tmp_path):
    raster_path, boundary_path, wgs84_box, _ = _create_synthetic_study_and_raster(tmp_path)

    res = analyze_polygon_area(wgs84_box, raster_path, boundary_path, region_name="Test Grid")

    assert res["total_pixels"] == 100
    assert np.isclose(res["total_area_km2"], 0.04, atol=1e-6)
    assert np.isclose(res["built_up_area_km2"], 0.016, atol=1e-6)
    assert np.isclose(res["built_up_percentage"], 40.0, atol=1e-2)
    assert np.isclose(res["unknown_percentage"], 5.0, atol=1e-2)
    # Non-built-up = 30 + 20 + 5 = 55 pixels (unknown excluded!)
    assert np.isclose(res["non_built_up_percentage"], 55.0, atol=1e-2)

    pct_sum = sum(c["percentage"] for c in res["categories"].values()) + res["unknown_percentage"]
    assert np.isclose(pct_sum, 100.0, atol=0.1)


def test_polygon_masking_subset_differs(tmp_path):
    raster_path, boundary_path, _, (west, north, to_wgs84) = _create_synthetic_study_and_raster(tmp_path)

    # Top 4 rows (40 pixels) are 100% Built-up (0)
    top_utm = box(west, north - 80.0, west + 200.0, north)
    top_wgs84 = shapely_transform(to_wgs84.transform, top_utm)

    res = analyze_polygon_area(top_wgs84, raster_path, boundary_path, region_name="Top 4 Rows")
    assert res["total_pixels"] == 40
    assert np.isclose(res["built_up_percentage"], 100.0, atol=1e-2)
    assert np.isclose(res["total_area_km2"], 0.016, atol=1e-6)


def test_boundary_clipping_sets_flag(tmp_path):
    raster_path, boundary_path, _, (west, north, to_wgs84) = _create_synthetic_study_and_raster(tmp_path)

    # Extends 200m further east outside the study boundary
    oversized_utm = box(west, north - 200.0, west + 400.0, north)
    oversized_wgs84 = shapely_transform(to_wgs84.transform, oversized_utm)

    res = analyze_polygon_area(oversized_wgs84, raster_path, boundary_path)
    assert res["was_clipped"] is True
    assert res["total_pixels"] == 100


def test_outside_boundary_raises_error(tmp_path):
    raster_path, boundary_path, _, (west, north, to_wgs84) = _create_synthetic_study_and_raster(tmp_path)

    outside_utm = box(west + 1000.0, north - 200.0, west + 1200.0, north)
    outside_wgs84 = shapely_transform(to_wgs84.transform, outside_utm)

    with pytest.raises(SelectionOutsideBoundaryError):
        analyze_polygon_area(outside_wgs84, raster_path, boundary_path)


def test_too_small_selection_raises_error(tmp_path):
    raster_path, boundary_path, _, (west, north, to_wgs84) = _create_synthetic_study_and_raster(tmp_path)

    tiny_utm = box(west + 10.0, north - 20.0, west + 20.0, north - 10.0)  # 100 m^2 < 1600 m^2
    tiny_wgs84 = shapely_transform(to_wgs84.transform, tiny_utm)

    with pytest.raises(SelectionTooSmallError):
        analyze_polygon_area(tiny_wgs84, raster_path, boundary_path)


def test_empty_selection_raises_error(tmp_path):
    raster_path, boundary_path, _, _ = _create_synthetic_study_and_raster(tmp_path)
    with pytest.raises(AreaAnalysisError):
        analyze_polygon_area(None, raster_path, boundary_path)
