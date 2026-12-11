"""Tests for spectral preprocessing and categorical raster alignment."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

import config
from src.preprocessing import (
    align_categorical_raster_to_reference,
    build_feature_stack,
    compute_spectral_indices,
    safe_normalized_difference,
    scale_reflectance,
)


def test_safe_normalized_difference_handles_zero_denominator():
    a = np.array([[0.4, 0.0], [0.2, np.nan]], dtype=np.float32)
    b = np.array([[0.2, 0.0], [0.2, 0.1]], dtype=np.float32)
    res = safe_normalized_difference(a, b)

    assert np.isclose(res[0, 0], (0.4 - 0.2) / (0.4 + 0.2))
    assert np.isnan(res[0, 1])  # 0 + 0 denominator
    assert np.isclose(res[1, 0], 0.0)
    assert np.isnan(res[1, 1])


def test_compute_spectral_indices_values():
    bands = {
        "B3": np.array([[0.10]], dtype=np.float32),
        "B4": np.array([[0.20]], dtype=np.float32),
        "B8": np.array([[0.60]], dtype=np.float32),
        "B11": np.array([[0.30]], dtype=np.float32),
    }
    indices = compute_spectral_indices(bands)
    assert np.isclose(indices["NDVI"][0, 0], (0.60 - 0.20) / (0.60 + 0.20))
    assert np.isclose(indices["NDBI"][0, 0], (0.30 - 0.60) / (0.30 + 0.60))
    assert np.isclose(indices["NDWI"][0, 0], (0.10 - 0.60) / (0.10 + 0.60))


def test_scale_reflectance_masks_zero_and_negative():
    raw = np.array([[2000, 0, -50]], dtype=np.int16)
    scaled = scale_reflectance(raw)
    assert np.isclose(scaled[0, 0], 0.2)
    assert np.isnan(scaled[0, 1])
    assert np.isnan(scaled[0, 2])


def test_build_feature_stack_order_and_validity(tmp_path):
    tif_path = tmp_path / "sample_s2.tif"
    transform = from_origin(300000, 2910000, 20, 20)
    data = np.full((6, 4, 4), 2000, dtype=np.int16)
    # Make pixel (0, 0) invalid
    data[:, 0, 0] = 0

    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=4,
        width=4,
        count=6,
        dtype="int16",
        crs="EPSG:32643",
        transform=transform,
    ) as dst:
        dst.write(data)

    features, valid_mask, _ = build_feature_stack(tif_path)
    assert features.shape == (4, 4, len(config.FEATURE_NAMES))
    assert not valid_mask[0, 0]
    assert valid_mask[1, 1]
    # B2 is index 0 -> 2000 / 10000 = 0.2
    assert np.isclose(features[1, 1, 0], 0.2)


def test_nearest_neighbor_categorical_alignment_preserves_class_ids(tmp_path):
    ref_path = tmp_path / "ref.tif"
    src_path = tmp_path / "src_cat.tif"
    dst_path = tmp_path / "dst_cat.tif"

    ref_tf = from_origin(300000, 2910000, 20, 20)
    src_tf = from_origin(300000, 2910000, 10, 10)

    with rasterio.open(
        ref_path, "w", driver="GTiff", height=4, width=4, count=1, dtype="uint8",
        crs="EPSG:32643", transform=ref_tf, nodata=config.NODATA_VALUE
    ) as dst:
        dst.write(np.zeros((1, 4, 4), dtype=np.uint8))

    src_arr = np.array([[0, 3] * 4] * 8, dtype=np.uint8)
    with rasterio.open(
        src_path, "w", driver="GTiff", height=8, width=8, count=1, dtype="uint8",
        crs="EPSG:32643", transform=src_tf, nodata=config.NODATA_VALUE
    ) as dst:
        dst.write(src_arr, 1)

    align_categorical_raster_to_reference(src_path, ref_path, dst_path)
    with rasterio.open(dst_path) as out:
        arr = out.read(1)
        assert set(np.unique(arr)).issubset({0, 3, config.NODATA_VALUE})
