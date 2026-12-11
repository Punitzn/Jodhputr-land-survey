"""Satellite image preprocessing and spectral index computation.

Computes NDVI, NDBI, and NDWI from Sentinel-2 surface reflectance bands,
handles zero denominators and invalid pixels safely, and builds feature
matrices in the exact column order expected by the Random Forest model.
"""

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject

import config


def safe_normalized_difference(band_a: np.ndarray, band_b: np.ndarray) -> np.ndarray:
    """Compute (A - B) / (A + B) safely, returning NaN where denominator is 0 or inputs are invalid."""
    a = band_a.astype(np.float32)
    b = band_b.astype(np.float32)
    numerator = a - b
    denominator = a + b

    valid = np.isfinite(a) & np.isfinite(b) & (np.abs(denominator) > 1e-6)
    result = np.full(a.shape, np.nan, dtype=np.float32)
    np.divide(numerator, denominator, out=result, where=valid)
    return result


def compute_spectral_indices(bands_dict: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Compute NDVI, NDBI, and NDWI from a dictionary of scaled reflectance bands.

    Required keys in bands_dict: B3, B4, B8, B11.
    """
    ndvi = safe_normalized_difference(bands_dict["B8"], bands_dict["B4"])
    ndbi = safe_normalized_difference(bands_dict["B11"], bands_dict["B8"])
    ndwi = safe_normalized_difference(bands_dict["B3"], bands_dict["B8"])
    return {"NDVI": ndvi, "NDBI": ndbi, "NDWI": ndwi}


def scale_reflectance(raw_bands: np.ndarray, scale: float = config.S2_REFLECTANCE_SCALE) -> np.ndarray:
    """Scale raw Sentinel-2 integer reflectance (0-10000) to float32 [0.0, 1.0+].

    Values <= 0 or non-finite are treated as NaN (invalid/no-data).
    """
    scaled = raw_bands.astype(np.float32)
    invalid = (~np.isfinite(scaled)) | (scaled <= 0)
    scaled = scaled / float(scale)
    scaled[invalid] = np.nan
    return scaled


def build_feature_stack(satellite_tif_path: Path) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Read a 6-band Sentinel-2 GeoTIFF and build a 9-feature array (H, W, 9).

    Returns:
        features: float32 array of shape (H, W, 9) ordered as config.FEATURE_NAMES.
        valid_mask: boolean array of shape (H, W) where all 9 features are finite.
        profile: rasterio profile dictionary of the source raster.
    """
    with rasterio.open(satellite_tif_path) as src:
        raw = src.read()  # (6, H, W)
        profile = src.profile.copy()

    if raw.shape[0] < len(config.SPECTRAL_BANDS):
        raise ValueError(
            f"Expected at least {len(config.SPECTRAL_BANDS)} bands in {satellite_tif_path}, "
            f"found {raw.shape[0]}."
        )

    scaled = scale_reflectance(raw[: len(config.SPECTRAL_BANDS)])
    bands_dict = {
        band_name: scaled[idx]
        for idx, band_name in enumerate(config.SPECTRAL_BANDS)
    }
    indices_dict = compute_spectral_indices(bands_dict)
    all_features = {**bands_dict, **indices_dict}

    # Stack in exact config.FEATURE_NAMES order -> (H, W, 9)
    feature_layers = [all_features[name] for name in config.FEATURE_NAMES]
    features = np.stack(feature_layers, axis=-1).astype(np.float32)
    valid_mask = np.all(np.isfinite(features), axis=-1)
    return features, valid_mask, profile


def align_categorical_raster_to_reference(
    src_path: Path,
    ref_path: Path,
    dst_path: Path,
) -> Path:
    """Reproject/resample a categorical raster to match a reference grid using nearest-neighbor.

    Nearest-neighbor prevents creating invalid interpolated class IDs.
    """
    with rasterio.open(ref_path) as ref:
        ref_profile = ref.profile.copy()
        ref_crs = ref.crs
        ref_transform = ref.transform
        ref_height = ref.height
        ref_width = ref.width

    with rasterio.open(src_path) as src:
        src_data = src.read(1)
        # Do not treat 0 (Built-up) as nodata if GeoTIFF defaulted nodata to 0
        src_nodata = (
            src.nodata
            if (src.nodata is not None and src.nodata != 0)
            else config.NODATA_VALUE
        )
        dst_data = np.full((ref_height, ref_width), config.NODATA_VALUE, dtype=np.uint8)

        reproject(
            source=src_data,
            destination=dst_data,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src_nodata,
            dst_transform=ref_transform,
            dst_crs=ref_crs,
            dst_nodata=config.NODATA_VALUE,
            resampling=Resampling.nearest,
        )

    ref_profile.pop("photometric", None)
    ref_profile.update(
        driver="GTiff",
        dtype="uint8",
        count=1,
        nodata=config.NODATA_VALUE,
        compress="lzw",
    )
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(dst_path, "w", **ref_profile) as dst:
        dst.write(dst_data, 1)

    return dst_path
