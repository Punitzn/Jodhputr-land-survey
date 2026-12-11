"""Tests for spatial block splitting, Random Forest training, and raster classification."""

import numpy as np
import rasterio
from rasterio.transform import from_origin

import config
from src.classification import classify_raster
from src.train_model import create_spatial_block_split_mask, train_and_evaluate


def test_spatial_block_split_has_both_train_and_test():
    is_test = create_spatial_block_split_mask(height=100, width=100, block_size=25, test_fraction=0.2)
    assert is_test.shape == (100, 100)
    assert np.any(is_test)
    assert np.any(~is_test)


def test_train_and_classify_pipeline_end_to_end(tmp_path):
    # Create a synthetic 6-band Sentinel-2 raster (60x60) and matching label raster
    tf = from_origin(300000.0, 2910000.0, 20.0, 20.0)
    sat_path = tmp_path / "sat.tif"
    dw_path = tmp_path / "dw.tif"
    model_path = tmp_path / "rf.joblib"
    metrics_path = tmp_path / "metrics.json"
    cls_path = tmp_path / "classified.tif"

    sat = np.full((6, 60, 60), 2000, dtype=np.int16)
    dw = np.zeros((60, 60), dtype=np.uint8)

    # Quadrant 0: Built-up (high B11)
    sat[4, :30, :30] = 4500
    dw[:30, :30] = 0
    # Quadrant 1: Vegetation (high B8)
    sat[3, :30, 30:] = 5000
    dw[:30, 30:] = 1
    # Quadrant 2: Barren
    sat[2, 30:, :30] = 3500
    dw[30:, :30] = 2
    # Quadrant 3: Water (high B3, low B8)
    sat[1, 30:, 30:] = 3000
    sat[3, 30:, 30:] = 400
    dw[30:, 30:] = 3

    with rasterio.open(
        sat_path, "w", driver="GTiff", height=60, width=60, count=6,
        dtype="int16", crs="EPSG:32643", transform=tf
    ) as dst:
        dst.write(sat)

    with rasterio.open(
        dw_path, "w", driver="GTiff", height=60, width=60, count=1,
        dtype="uint8", crs="EPSG:32643", transform=tf, nodata=config.NODATA_VALUE
    ) as dst:
        dst.write(dw, 1)

    metrics = train_and_evaluate(
        [("test_period", sat_path, dw_path)],
        model_path=model_path,
        metrics_path=metrics_path,
    )
    assert metrics["training_samples"] > 0
    assert metrics["testing_samples"] > 0
    assert 0.0 <= metrics["accuracy"] <= 1.0

    classify_raster(sat_path, cls_path, model_path=model_path)
    with rasterio.open(cls_path) as out:
        pred = out.read(1)
        assert pred.shape == (60, 60)
        assert set(np.unique(pred)).issubset({0, 1, 2, 3, config.NODATA_VALUE})
