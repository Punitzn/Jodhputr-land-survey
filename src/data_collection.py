"""Google Earth Engine data collection for Sentinel-2 and Dynamic World.

Downloads cloud-masked Sentinel-2 surface reflectance composites
(COPERNICUS/S2_SR_HARMONIZED) and high-confidence Dynamic World reference
labels (GOOGLE/DYNAMICWORLD/V1) for the Jodhpur urban study boundary.
"""

import io
import json
import os
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Optional, Tuple

import ee
import geopandas as gpd
import numpy as np
import rasterio
import requests

import config
from src.preprocessing import align_categorical_raster_to_reference


GEE_AUTH_INSTRUCTIONS = """
Google Earth Engine is not authenticated or no Cloud Project is configured.

To set up Google Earth Engine:
1. Register for Earth Engine at https://earthengine.google.com/signup/
2. Create or select a Google Cloud Project with the Earth Engine API enabled.
3. Run authentication in your terminal (inside the virtual environment):
      earthengine authenticate
4. Set your Google Cloud Project ID (either via CLI or environment variable):
      earthengine set_project YOUR_GCP_PROJECT_ID
   or:
      export EE_PROJECT=YOUR_GCP_PROJECT_ID
5. Re-run:
      python run_pipeline.py
""".strip()


def initialize_ee(project_id: Optional[str] = None) -> None:
    """Initialize the Google Earth Engine Python API with clear error reporting."""
    resolved_project = project_id or os.environ.get("EE_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT")
    try:
        if resolved_project:
            ee.Initialize(project=resolved_project)
        else:
            ee.Initialize()
    except Exception as exc:
        raise RuntimeError(
            f"Failed to initialize Google Earth Engine ({exc}).\n\n{GEE_AUTH_INSTRUCTIONS}"
        ) from exc


def load_study_geometry(boundary_path: Path = config.JODHPUR_BOUNDARY_PATH) -> ee.Geometry:
    """Load the Jodhpur study boundary GeoJSON as an Earth Engine Geometry."""
    gdf = gpd.read_file(boundary_path).to_crs(config.MAP_CRS)
    union_geom = gdf.geometry.union_all()
    geojson_dict = json.loads(gpd.GeoSeries([union_geom]).to_json())
    coords = geojson_dict["features"][0]["geometry"]
    return ee.Geometry(coords)


def get_date_range(period_key: str) -> Tuple[str, str]:
    """Return (start_date, end_date) ISO strings for a configured observation period."""
    if period_key not in config.OBSERVATION_PERIODS:
        raise ValueError(f"Unknown observation period: {period_key}")

    cfg = config.OBSERVATION_PERIODS[period_key]
    if "start_date" in cfg and "end_date" in cfg:
        return cfg["start_date"], cfg["end_date"]

    lookback_days = cfg.get("lookback_days", 90)
    end_dt = datetime.now(timezone.utc).date()
    start_dt = end_dt - timedelta(days=lookback_days)
    return start_dt.isoformat(), end_dt.isoformat()


def mask_s2_clouds(image: ee.Image) -> ee.Image:
    """Mask clouds, cirrus, and cloud shadows in Sentinel-2 SR imagery using QA60 and SCL."""
    qa = image.select("QA60")
    cloud_bit_mask = 1 << 10
    cirrus_bit_mask = 1 << 11
    qa_mask = qa.bitwiseAnd(cloud_bit_mask).eq(0).And(qa.bitwiseAnd(cirrus_bit_mask).eq(0))

    scl = image.select("SCL")
    # Keep vegetation(4), bare/soil(5), water(6), unclassified(7); mask shadow(3), clouds(8,9,10), snow(11)
    scl_mask = (
        scl.neq(3)
        .And(scl.neq(8))
        .And(scl.neq(9))
        .And(scl.neq(10))
        .And(scl.neq(11))
    )
    return image.updateMask(qa_mask.And(scl_mask))


def _download_ee_geotiff(
    image: ee.Image,
    region: ee.Geometry,
    output_path: Path,
    scale: int = config.PIXEL_SIZE_METRES,
    crs: str = config.ANALYSIS_CRS,
    max_retries: int = 3,
) -> Path:
    """Download an Earth Engine image directly as a single GeoTIFF file with retries."""
    url = image.getDownloadURL(
        {
            "region": region,
            "scale": scale,
            "crs": crs,
            "format": "GEO_TIFF",
        }
    )
    response = None
    for attempt in range(1, max_retries + 1):
        response = requests.get(url, timeout=300)
        if response.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
            wait_s = 3 * attempt
            print(f"     Transient HTTP {response.status_code} from Earth Engine; retrying in {wait_s}s...")
            time.sleep(wait_s)
            continue
        response.raise_for_status()
        break

    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = response.content

    # GEE may return a raw GeoTIFF or a zip containing a .tif
    if content[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            tif_names = [n for n in zf.namelist() if n.lower().endswith(".tif")]
            if not tif_names:
                raise RuntimeError("Earth Engine download zip contained no GeoTIFF file.")
            with open(output_path, "wb") as f:
                f.write(zf.read(tif_names[0]))
    else:
        with open(output_path, "wb") as f:
            f.write(content)

    return output_path


def download_sentinel2_composite(
    period_key: str,
    boundary_path: Path = config.JODHPUR_BOUNDARY_PATH,
    output_tif_path: Optional[Path] = None,
    metadata_path: Optional[Path] = None,
) -> Dict:
    """Download a cloud-masked Sentinel-2 median composite for Jodhpur and save metadata."""
    region = load_study_geometry(boundary_path)
    start_date, end_date = get_date_range(period_key)
    max_cloud = config.OBSERVATION_PERIODS[period_key].get("max_cloud_pct", 20)

    collection = (
        ee.ImageCollection(config.S2_COLLECTION)
        .filterBounds(region)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud))
    )

    count = collection.size().getInfo()
    if count == 0:
        raise RuntimeError(
            f"No Sentinel-2 scenes found for period '{period_key}' "
            f"({start_date} to {end_date}) with cloud cover < {max_cloud}%."
        )

    # Record actual observation dates from the filtered scenes
    timestamps = collection.aggregate_array("system:time_start").getInfo()
    obs_dates = sorted(
        {
            datetime.fromtimestamp(ts / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
            for ts in timestamps
        }
    )

    composite = (
        collection.map(mask_s2_clouds)
        .select(config.SPECTRAL_BANDS)
        .median()
        .clip(region)
        .toInt16()
    )

    out_dir = config.get_period_output_dir(period_key)
    tif_path = output_tif_path or (out_dir / "satellite.tif")
    meta_path = metadata_path or (out_dir / "metadata.json")

    _download_ee_geotiff(composite, region=region, output_path=tif_path)

    with rasterio.open(tif_path) as src:
        width, height = src.width, src.height
        crs_str = str(src.crs)

    metadata = {
        "period_key": period_key,
        "label": config.OBSERVATION_PERIODS[period_key]["label"],
        "dataset": config.S2_COLLECTION,
        "requested_start_date": start_date,
        "requested_end_date": end_date,
        "actual_observation_dates": obs_dates,
        "earliest_scene_date": obs_dates[0] if obs_dates else start_date,
        "latest_scene_date": obs_dates[-1] if obs_dates else end_date,
        "scene_count": count,
        "max_cloud_pct_filter": max_cloud,
        "crs": crs_str,
        "resolution_metres": config.PIXEL_SIZE_METRES,
        "width": width,
        "height": height,
        "bands": config.SPECTRAL_BANDS,
        "note": "Median composite of cloud-masked Sentinel-2 SR scenes (not live/real-time imagery).",
    }
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def download_dynamic_world_labels(
    period_key: str,
    reference_tif_path: Path,
    output_tif_path: Path,
    boundary_path: Path = config.JODHPUR_BOUNDARY_PATH,
) -> Path:
    """Download high-confidence Dynamic World reference labels aligned to Sentinel-2 grid.

    Maps Dynamic World's 9 classes into the 4 project classes and masks out
    snow/ice and pixels with max probability < DW_CONFIDENCE_THRESHOLD.
    """
    region = load_study_geometry(boundary_path)
    start_date, end_date = get_date_range(period_key)

    dw_col = (
        ee.ImageCollection(config.DW_COLLECTION)
        .filterBounds(region)
        .filterDate(start_date, end_date)
    )
    if dw_col.size().getInfo() == 0:
        raise RuntimeError(
            f"No Dynamic World labels found for period '{period_key}' ({start_date} to {end_date})."
        )

    prob_bands = [
        "water", "trees", "grass", "flooded_vegetation",
        "crops", "shrub_and_scrub", "built", "bare", "snow_and_ice",
    ]
    mean_probs = dw_col.select(prob_bands).mean()

    # Aggregate Dynamic World probabilities into the 4 project classes so
    # vegetation sub-classes (trees, grass, crops, shrub, flooded) combine cleanly.
    p_built = mean_probs.select("built")
    p_veg = mean_probs.select(
        ["trees", "grass", "flooded_vegetation", "crops", "shrub_and_scrub"]
    ).reduce(ee.Reducer.sum())
    p_bare = mean_probs.select("bare")
    p_water = mean_probs.select("water")

    proj_stack = ee.Image.cat([p_built, p_veg, p_bare, p_water])
    max_prob = proj_stack.reduce(ee.Reducer.max())
    proj_label = proj_stack.toArray().arrayArgmax().arrayGet([0])

    # Exclude pixels dominated by snow/ice or below confidence threshold
    is_snow = mean_probs.select("snow_and_ice").gte(0.5)
    confident = proj_label.where(
        max_prob.lt(config.DW_CONFIDENCE_THRESHOLD).Or(is_snow),
        config.NODATA_VALUE,
    )
    confident = confident.clip(region).unmask(config.NODATA_VALUE).toInt16()

    raw_dw_path = output_tif_path.with_name(f"{output_tif_path.stem}_raw.tif")
    _download_ee_geotiff(confident, region=region, output_path=raw_dw_path)

    # Align exactly to the Sentinel-2 reference raster using nearest-neighbor
    align_categorical_raster_to_reference(raw_dw_path, reference_tif_path, output_tif_path)
    if raw_dw_path.exists():
        raw_dw_path.unlink()

    return output_tif_path
