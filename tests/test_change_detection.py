"""Tests for historical land-cover change detection."""

import json
import numpy as np
import pyproj
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box
from shapely.ops import transform as shapely_transform

import config
from src.change_detection import RasterAlignmentError, compare_periods


def _write_raster(path, arr, west=300000.0, north=2910000.0, pixel_size=20.0, crs="EPSG:32643"):
    tf = from_origin(west, north, pixel_size, pixel_size)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=arr.shape[0],
        width=arr.shape[1],
        count=1,
        dtype="uint8",
        crs=crs,
        transform=tf,
        nodata=config.NODATA_VALUE,
    ) as dst:
        dst.write(arr, 1)


def _create_boundary(tmp_path, west=300000.0, north=2910000.0, size_m=200.0):
    utm_box = box(west, north - size_m, west + size_m, north)
    to_wgs84 = pyproj.Transformer.from_crs("EPSG:32643", "EPSG:4326", always_xy=True)
    wgs84_box = shapely_transform(to_wgs84.transform, utm_box)
    boundary_path = tmp_path / "study.geojson"
    fc = {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "properties": {}, "geometry": json.loads(json.dumps(wgs84_box.__geo_interface__))}],
    }
    boundary_path.write_text(json.dumps(fc), encoding="utf-8")
    return boundary_path, wgs84_box


def test_common_valid_mask_and_percentage_points(tmp_path):
    # 10x10 grid = 100 pixels.
    # t1: 20 built-up (0), 70 barren (2), 10 unknown (255)
    # t2: 30 built-up (0) (the first 20 + 10 converted from barren, plus the 10 unknown in t1 become built-up in t2!)
    # Common valid pixels = 90 (the 10 unknown in t1 must be EXCLUDED from both!)
    arr1 = np.array([0] * 20 + [2] * 70 + [config.NODATA_VALUE] * 10, dtype=np.uint8).reshape(10, 10)
    arr2 = np.array([0] * 30 + [2] * 60 + [0] * 10, dtype=np.uint8).reshape(10, 10)

    p1 = tmp_path / "t1.tif"
    p2 = tmp_path / "t2.tif"
    _write_raster(p1, arr1)
    _write_raster(p2, arr2)
    boundary_path, wgs84_box = _create_boundary(tmp_path)

    res, _, _, _ = compare_periods(wgs84_box, p1, p2, "2020", "2023", boundary_path)

    # Common valid coverage is 90 / 100 = 90%
    assert np.isclose(res["common_valid_coverage_pct"], 90.0, atol=1e-2)
    # Over 90 common valid pixels: t1 built-up = 20/90 (22.22%), t2 built-up = 30/90 (33.33%)
    assert np.isclose(res["built_up_t1_pct"], 22.22, atol=0.05)
    assert np.isclose(res["built_up_t2_pct"], 33.33, atol=0.05)
    assert np.isclose(res["built_up_pct_point_change"], 11.11, atol=0.05)
    # Newly built-up = 10 pixels * 400 m^2 = 0.004 km^2
    assert np.isclose(res["newly_built_up_area_km2"], 0.004, atol=1e-6)


def test_identical_year_comparison_zero_change(tmp_path):
    arr = np.full((10, 10), 1, dtype=np.uint8)
    p1 = tmp_path / "t1.tif"
    _write_raster(p1, arr)
    boundary_path, wgs84_box = _create_boundary(tmp_path)

    res, _, _, _ = compare_periods(wgs84_box, p1, p1, "2020", "2020", boundary_path)
    assert res["built_up_change_km2"] == 0.0
    assert res["built_up_pct_point_change"] == 0.0
    assert res["newly_built_up_area_km2"] == 0.0


def test_misaligned_rasters_raise_error(tmp_path):
    p1 = tmp_path / "t1.tif"
    p2 = tmp_path / "t2.tif"
    _write_raster(p1, np.zeros((10, 10), dtype=np.uint8))
    _write_raster(p2, np.zeros((8, 8), dtype=np.uint8))
    boundary_path, wgs84_box = _create_boundary(tmp_path)

    with pytest.raises(RasterAlignmentError):
        compare_periods(wgs84_box, p1, p2, "2020", "2023", boundary_path)


def test_missing_raster_raises_file_not_found(tmp_path):
    p1 = tmp_path / "t1.tif"
    _write_raster(p1, np.zeros((10, 10), dtype=np.uint8))
    boundary_path, wgs84_box = _create_boundary(tmp_path)

    with pytest.raises(FileNotFoundError):
        compare_periods(wgs84_box, p1, tmp_path / "missing.tif", "2020", "2023", boundary_path)
