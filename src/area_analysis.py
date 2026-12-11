"""Dynamic geographical area calculation from classified land-cover rasters.

Transforms user-selected polygons from WGS 84 (EPSG:4326) to the raster's
projected CRS (EPSG:32643), clips to the Jodhpur study boundary, extracts
only the pixels inside the clipped polygon, and computes areas in km^2 and
percentages using the affine pixel area.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import geopandas as gpd
import numpy as np
import pyproj
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shapely_transform
from shapely.validation import make_valid

import config


class AreaAnalysisError(ValueError):
    """Base error for invalid or unusable geographical selections."""


class SelectionOutsideBoundaryError(AreaAnalysisError):
    """Raised when the selected polygon does not intersect the study boundary."""


class SelectionTooSmallError(AreaAnalysisError):
    """Raised when the clipped selection is too small for reliable pixel statistics."""


def parse_and_validate_geometry(geom_input: Union[dict, BaseGeometry]) -> BaseGeometry:
    """Convert a GeoJSON dict/Feature or Shapely geometry into a valid Shapely geometry."""
    if geom_input is None:
        raise AreaAnalysisError("No geographical area selected.")

    if isinstance(geom_input, dict):
        if geom_input.get("type") == "Feature":
            geom_input = geom_input.get("geometry")
        elif geom_input.get("type") == "FeatureCollection":
            features = geom_input.get("features", [])
            if not features:
                raise AreaAnalysisError("Selected GeoJSON FeatureCollection is empty.")
            geom_input = features[0].get("geometry")
        geom = shape(geom_input)
    elif isinstance(geom_input, BaseGeometry):
        geom = geom_input
    else:
        raise AreaAnalysisError("Unsupported geometry type.")

    if geom.is_empty:
        raise AreaAnalysisError("Selected geometry is empty.")

    if not geom.is_valid:
        geom = make_valid(geom)
        if geom.is_empty or not geom.is_valid:
            raise AreaAnalysisError("Selected polygon is invalid and could not be repaired.")

    if geom.geom_type not in ("Polygon", "MultiPolygon"):
        raise AreaAnalysisError(
            f"Please draw a Polygon or Rectangle (got {geom.geom_type})."
        )

    return geom


def load_study_boundary_geom(
    boundary_path: Path = config.JODHPUR_BOUNDARY_PATH,
    target_crs: str = config.ANALYSIS_CRS,
) -> BaseGeometry:
    """Load the Jodhpur study boundary and project it to target_crs."""
    gdf = gpd.read_file(boundary_path).to_crs(target_crs)
    return gdf.geometry.union_all()


def prepare_clipped_geometry(
    selected_geom_wgs84: Union[dict, BaseGeometry],
    raster_crs,
    study_boundary_path: Path = config.JODHPUR_BOUNDARY_PATH,
) -> Tuple[BaseGeometry, bool, float]:
    """Validate, reproject to raster_crs, and clip a polygon to the study boundary.

    Returns:
        clipped_geom: Shapely geometry in raster_crs.
        was_clipped: True if the selection extended outside the study boundary.
        vector_area_km2: Area of clipped_geom in km^2.
    """
    geom_wgs84 = parse_and_validate_geometry(selected_geom_wgs84)

    transformer = pyproj.Transformer.from_crs(
        config.MAP_CRS, raster_crs, always_xy=True
    )
    geom_projected = shapely_transform(transformer.transform, geom_wgs84)

    if geom_projected.area <= 0:
        raise SelectionTooSmallError("Selected polygon has zero area.")

    study_geom = load_study_boundary_geom(study_boundary_path, target_crs=str(raster_crs))
    clipped = geom_projected.intersection(study_geom)

    if clipped.is_empty or clipped.area <= 0:
        raise SelectionOutsideBoundaryError(
            "Selected area lies completely outside the Jodhpur study boundary."
        )

    # Consider clipped if > 0.1% of the drawn polygon fell outside the boundary
    was_clipped = (geom_projected.area - clipped.area) > (0.001 * geom_projected.area)

    if clipped.area < config.MIN_SELECTION_AREA_M2:
        raise SelectionTooSmallError(
            f"Selected area ({clipped.area:.0f} m²) is too small for 20 m satellite "
            f"pixel analysis (minimum {config.MIN_SELECTION_AREA_M2:.0f} m²)."
        )

    return clipped, was_clipped, clipped.area / 1_000_000.0


def analyze_polygon_area(
    selected_geom_wgs84: Union[dict, BaseGeometry],
    classified_raster_path: Path,
    study_boundary_path: Path = config.JODHPUR_BOUNDARY_PATH,
    region_name: str = "Selected Region",
) -> Dict:
    """Compute land-cover area (km^2) and percentages inside a polygon on a classified raster."""
    if not classified_raster_path.exists():
        raise FileNotFoundError(f"Classified raster not found: {classified_raster_path}")

    with rasterio.open(classified_raster_path) as src:
        if src.crs is None or not src.crs.is_projected:
            raise AreaAnalysisError(
                f"Raster CRS must be a projected coordinate system in metres (got {src.crs})."
            )

        clipped_geom, was_clipped, vector_area_km2 = prepare_clipped_geometry(
            selected_geom_wgs84, src.crs, study_boundary_path
        )

        # Read only the bounding window overlapping the clipped polygon for speed
        minx, miny, maxx, maxy = clipped_geom.bounds
        window = from_bounds(minx, miny, maxx, maxy, transform=src.transform)
        window = window.round_offsets().round_lengths()
        # Clamp window to raster bounds
        col_off = max(0, int(window.col_off))
        row_off = max(0, int(window.row_off))
        width = min(src.width - col_off, int(window.width) + 1)
        height = min(src.height - row_off, int(window.height) + 1)

        if width <= 0 or height <= 0:
            raise SelectionOutsideBoundaryError(
                "Selected area does not overlap the classified raster extent."
            )

        read_win = rasterio.windows.Window(col_off, row_off, width, height)
        band = src.read(1, window=read_win)
        win_transform = src.window_transform(read_win)

    # Exact pixel area in m^2 using determinant of affine transform
    pixel_area_m2 = abs(
        win_transform.a * win_transform.e - win_transform.b * win_transform.d
    )

    inside_mask = geometry_mask(
        [clipped_geom],
        out_shape=band.shape,
        transform=win_transform,
        invert=True,
    )
    total_pixels = int(np.sum(inside_mask))
    if total_pixels == 0:
        raise SelectionTooSmallError(
            "Selected polygon is too small to contain any 20 m pixel centers."
        )

    total_area_km2 = (total_pixels * pixel_area_m2) / 1_000_000.0

    categories = {}
    valid_pixels = 0
    for cid, cname in config.CLASS_NAMES.items():
        count = int(np.sum(inside_mask & (band == cid)))
        area_km2 = (count * pixel_area_m2) / 1_000_000.0
        pct = (count / total_pixels) * 100.0
        categories[cname] = {
            "class_id": cid,
            "pixels": count,
            "area_km2": round(area_km2, 4),
            "percentage": round(pct, 2),
            "color": config.CLASS_COLORS[cid],
        }
        valid_pixels += count

    unknown_pixels = total_pixels - valid_pixels
    unknown_area_km2 = (unknown_pixels * pixel_area_m2) / 1_000_000.0
    unknown_pct = (unknown_pixels / total_pixels) * 100.0

    valid_area_km2 = (valid_pixels * pixel_area_m2) / 1_000_000.0
    built_up_km2 = categories["Built-up"]["area_km2"]
    built_up_pct = categories["Built-up"]["percentage"]

    # Non-built-up = Vegetation + Barren land + Water (excludes Unknown)
    non_built_up_pixels = (
        categories["Vegetation"]["pixels"]
        + categories["Barren land"]["pixels"]
        + categories["Water"]["pixels"]
    )
    non_built_up_km2 = (non_built_up_pixels * pixel_area_m2) / 1_000_000.0
    non_built_up_pct = (non_built_up_pixels / total_pixels) * 100.0

    built_to_nonbuilt_ratio: Optional[float] = None
    if non_built_up_km2 > 0:
        built_to_nonbuilt_ratio = round(built_up_km2 / non_built_up_km2, 3)

    return {
        "region_name": region_name,
        "was_clipped": was_clipped,
        "vector_area_km2": round(vector_area_km2, 4),
        "total_area_km2": round(total_area_km2, 4),
        "valid_classified_area_km2": round(valid_area_km2, 4),
        "total_pixels": total_pixels,
        "valid_pixels": valid_pixels,
        "unknown_pixels": unknown_pixels,
        "unknown_area_km2": round(unknown_area_km2, 4),
        "unknown_percentage": round(unknown_pct, 2),
        "built_up_area_km2": round(built_up_km2, 4),
        "built_up_percentage": round(built_up_pct, 2),
        "non_built_up_area_km2": round(non_built_up_km2, 4),
        "non_built_up_percentage": round(non_built_up_pct, 2),
        "built_to_nonbuilt_ratio": built_to_nonbuilt_ratio,
        "pixel_area_m2": round(pixel_area_m2, 2),
        "categories": categories,
    }
