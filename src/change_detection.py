"""Historical land-cover change detection between two observation periods.

Uses a common valid-pixel mask across both classified rasters so that
differences in cloud cover or missing data do not create artificial change.
Calculates absolute area deltas (km^2) and percentage-point changes.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
from shapely.geometry.base import BaseGeometry

import config
from src.area_analysis import (
    AreaAnalysisError,
    SelectionOutsideBoundaryError,
    SelectionTooSmallError,
    prepare_clipped_geometry,
)


class RasterAlignmentError(ValueError):
    """Raised when two rasters do not share the same CRS, dimensions, or transform."""


def verify_raster_alignment(src_a: rasterio.DatasetReader, src_b: rasterio.DatasetReader) -> None:
    """Verify that two open rasters share the same CRS, shape, and affine transform."""
    if src_a.crs != src_b.crs:
        raise RasterAlignmentError(f"CRS mismatch: {src_a.crs} vs {src_b.crs}")
    if (src_a.height, src_a.width) != (src_b.height, src_b.width):
        raise RasterAlignmentError(
            f"Dimension mismatch: {(src_a.height, src_a.width)} vs {(src_b.height, src_b.width)}"
        )
    if not src_a.transform.almost_equals(src_b.transform, precision=1e-4):
        raise RasterAlignmentError(
            f"Transform mismatch: {src_a.transform} vs {src_b.transform}"
        )


def compare_periods(
    selected_geom_wgs84: Union[dict, BaseGeometry],
    raster_t1_path: Path,
    raster_t2_path: Path,
    period_t1_label: str,
    period_t2_label: str,
    study_boundary_path: Path = config.JODHPUR_BOUNDARY_PATH,
    region_name: str = "Selected Region",
) -> Tuple[Dict, Optional[np.ndarray], Optional[rasterio.Affine], Optional[str]]:
    """Compare land cover between two aligned classified rasters inside a selected polygon.

    Returns:
        result: Dictionary of comparable statistics and category deltas.
        new_built_mask: 2D uint8 array (1 = newly built-up, 0 = other, 255 = outside/invalid)
                        within the clipped window, for optional map visualization.
        win_transform: Affine transform of the cropped window.
        crs_str: CRS string of the rasters.
    """
    if not raster_t1_path.exists():
        raise FileNotFoundError(f"Earlier classified raster not found: {raster_t1_path}")
    if not raster_t2_path.exists():
        raise FileNotFoundError(f"Later classified raster not found: {raster_t2_path}")

    with rasterio.open(raster_t1_path) as src1, rasterio.open(raster_t2_path) as src2:
        verify_raster_alignment(src1, src2)
        if src1.crs is None or not src1.crs.is_projected:
            raise AreaAnalysisError(
                f"Raster CRS must be projected in metres (got {src1.crs})."
            )

        clipped_geom, was_clipped, _ = prepare_clipped_geometry(
            selected_geom_wgs84, src1.crs, study_boundary_path
        )

        minx, miny, maxx, maxy = clipped_geom.bounds
        window = from_bounds(minx, miny, maxx, maxy, transform=src1.transform)
        window = window.round_offsets().round_lengths()

        col_off = max(0, int(window.col_off))
        row_off = max(0, int(window.row_off))
        width = min(src1.width - col_off, int(window.width) + 1)
        height = min(src1.height - row_off, int(window.height) + 1)

        if width <= 0 or height <= 0:
            raise SelectionOutsideBoundaryError("Selected area does not overlap raster extent.")

        read_win = rasterio.windows.Window(col_off, row_off, width, height)
        band1 = src1.read(1, window=read_win)
        band2 = src2.read(1, window=read_win)
        win_transform = src1.window_transform(read_win)
        crs_str = str(src1.crs)

    pixel_area_m2 = abs(
        win_transform.a * win_transform.e - win_transform.b * win_transform.d
    )

    inside_mask = geometry_mask(
        [clipped_geom],
        out_shape=band1.shape,
        transform=win_transform,
        invert=True,
    )
    total_selected_pixels = int(np.sum(inside_mask))
    if total_selected_pixels == 0:
        raise SelectionTooSmallError("Selected polygon contains no 20 m pixel centers.")

    valid_classes = list(config.CLASS_NAMES.keys())
    common_valid_mask = (
        inside_mask & np.isin(band1, valid_classes) & np.isin(band2, valid_classes)
    )
    common_valid_pixels = int(np.sum(common_valid_mask))
    if common_valid_pixels == 0:
        raise AreaAnalysisError(
            "Insufficient overlapping valid pixels between the two observation periods."
        )

    total_selected_area_km2 = (total_selected_pixels * pixel_area_m2) / 1_000_000.0
    common_valid_area_km2 = (common_valid_pixels * pixel_area_m2) / 1_000_000.0
    coverage_pct = (common_valid_pixels / total_selected_pixels) * 100.0

    category_changes = {}
    for cid, cname in config.CLASS_NAMES.items():
        c1 = int(np.sum(common_valid_mask & (band1 == cid)))
        c2 = int(np.sum(common_valid_mask & (band2 == cid)))

        area1 = (c1 * pixel_area_m2) / 1_000_000.0
        area2 = (c2 * pixel_area_m2) / 1_000_000.0
        pct1 = (c1 / common_valid_pixels) * 100.0
        pct2 = (c2 / common_valid_pixels) * 100.0

        category_changes[cname] = {
            "class_id": cid,
            "color": config.CLASS_COLORS[cid],
            "t1_area_km2": round(area1, 4),
            "t2_area_km2": round(area2, 4),
            "area_change_km2": round(area2 - area1, 4),
            "t1_pct": round(pct1, 2),
            "t2_pct": round(pct2, 2),
            "pct_point_change": round(pct2 - pct1, 2),
        }

    # Newly built-up: non-built-up (1, 2, 3) in t1 -> built-up (0) in t2
    newly_built_bool = common_valid_mask & np.isin(band1, [1, 2, 3]) & (band2 == 0)
    newly_built_pixels = int(np.sum(newly_built_bool))
    newly_built_area_km2 = (newly_built_pixels * pixel_area_m2) / 1_000_000.0

    new_built_mask = np.full(band1.shape, config.NODATA_VALUE, dtype=np.uint8)
    new_built_mask[common_valid_mask] = 0
    new_built_mask[newly_built_bool] = 1

    built_change = category_changes["Built-up"]
    result = {
        "region_name": region_name,
        "period_t1": period_t1_label,
        "period_t2": period_t2_label,
        "was_clipped": was_clipped,
        "total_selected_area_km2": round(total_selected_area_km2, 4),
        "common_valid_area_km2": round(common_valid_area_km2, 4),
        "common_valid_coverage_pct": round(coverage_pct, 2),
        "built_up_t1_km2": built_change["t1_area_km2"],
        "built_up_t2_km2": built_change["t2_area_km2"],
        "built_up_change_km2": built_change["area_change_km2"],
        "built_up_t1_pct": built_change["t1_pct"],
        "built_up_t2_pct": built_change["t2_pct"],
        "built_up_pct_point_change": built_change["pct_point_change"],
        "newly_built_up_area_km2": round(newly_built_area_km2, 4),
        "categories": category_changes,
        "disclaimer": (
            "Detected changes are Machine Learning estimates computed over pixels valid "
            "in both observation periods and may contain classification noise."
        ),
    }

    return result, new_built_mask, win_transform, crs_str
