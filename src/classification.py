"""Land-cover classification pipeline using the trained Random Forest model.

Predicts per-pixel land-cover classes on preprocessed Sentinel-2 rasters,
preserves CRS and affine geotransform, writes classified GeoTIFFs with
explicit NoData=255, and generates RGBA preview PNGs.
"""

from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import rasterio
from PIL import Image

import config
from src.preprocessing import build_feature_stack


def load_trained_model(model_path: Path = config.MODEL_PATH):
    """Load the saved Random Forest bundle and validate feature names."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python run_pipeline.py` first."
        )
    bundle = joblib.load(model_path)
    if bundle.get("feature_names") != config.FEATURE_NAMES:
        raise ValueError(
            f"Model feature names {bundle.get('feature_names')} do not match "
            f"expected {config.FEATURE_NAMES}."
        )
    return bundle["model"]


def classify_raster(
    satellite_tif_path: Path,
    output_classified_path: Path,
    model_path: Path = config.MODEL_PATH,
    preview_png_path: Optional[Path] = None,
    batch_size: int = 100_000,
) -> Path:
    """Classify a Sentinel-2 GeoTIFF into a single-band uint8 land-cover GeoTIFF."""
    model = load_trained_model(model_path)
    features, valid_mask, profile = build_feature_stack(satellite_tif_path)

    height, width, n_features = features.shape
    classified = np.full((height, width), config.NODATA_VALUE, dtype=np.uint8)

    valid_rows, valid_cols = np.where(valid_mask)
    total_valid = len(valid_rows)

    if total_valid > 0:
        flat_features = features[valid_rows, valid_cols, :]
        preds = np.empty(total_valid, dtype=np.uint8)
        for start in range(0, total_valid, batch_size):
            end = min(start + batch_size, total_valid)
            preds[start:end] = model.predict(flat_features[start:end]).astype(np.uint8)
        classified[valid_rows, valid_cols] = preds

    out_profile = profile.copy()
    out_profile.pop("photometric", None)
    out_profile.update(
        driver="GTiff",
        dtype="uint8",
        count=1,
        nodata=config.NODATA_VALUE,
        compress="lzw",
    )
    output_classified_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_classified_path, "w", **out_profile) as dst:
        dst.write(classified, 1)

    if preview_png_path is not None:
        save_classified_preview_png(classified, preview_png_path)

    return output_classified_path


def save_classified_preview_png(classified: np.ndarray, output_png_path: Path) -> Path:
    """Render a classified 2D array into an RGBA PNG using config.CLASS_RGBA."""
    height, width = classified.shape
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    for class_id, color in config.CLASS_RGBA.items():
        rgba[classified == class_id] = color

    output_png_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(output_png_path)
    return output_png_path
