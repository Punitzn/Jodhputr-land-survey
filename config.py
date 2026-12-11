"""Central configuration for the Jodhpur Land Analyzer application.

Stores project paths, coordinate reference systems, satellite bands,
land-cover class definitions, colors, and observation period settings.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Directory structure
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
BOUNDARIES_DIR = DATA_DIR / "boundaries"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
TRAINING_DIR = DATA_DIR / "training"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
DOCS_DIR = BASE_DIR / "docs"

# Boundary files
JODHPUR_BOUNDARY_PATH = BOUNDARIES_DIR / "jodhpur.geojson"
LOCALITIES_BOUNDARY_PATH = BOUNDARIES_DIR / "localities.geojson"

# Model artifacts
MODEL_PATH = MODELS_DIR / "random_forest.joblib"
MODEL_METRICS_PATH = MODELS_DIR / "model_metrics.json"

# ---------------------------------------------------------------------------
# Geographical & Raster settings
# ---------------------------------------------------------------------------
# Jodhpur city center (approx. Clock Tower / Old City)
JODHPUR_CENTER_LAT = 26.2389
JODHPUR_CENTER_LON = 73.0243
DEFAULT_MAP_ZOOM = 12

# Coordinate Reference Systems
MAP_CRS = "EPSG:4326"       # WGS 84 geographic (lat/lon) for Folium / GeoJSON
ANALYSIS_CRS = "EPSG:32643"  # WGS 84 / UTM Zone 43N (72E-78E) for metric area

# Common analysis grid resolution in metres
PIXEL_SIZE_METRES = 20

# Sentinel-2 dataset & bands
S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
DW_COLLECTION = "GOOGLE/DYNAMICWORLD/V1"

SPECTRAL_BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]
DERIVED_INDICES = ["NDVI", "NDBI", "NDWI"]
FEATURE_NAMES = SPECTRAL_BANDS + DERIVED_INDICES

# Sentinel-2 surface reflectance scale factor (0-10000 -> 0.0-1.0)
S2_REFLECTANCE_SCALE = 10000.0

# ---------------------------------------------------------------------------
# Land-cover classes & visualization palette
# ---------------------------------------------------------------------------
NODATA_VALUE = 255

CLASS_NAMES = {
    0: "Built-up",
    1: "Vegetation",
    2: "Barren land",
    3: "Water",
}

# Hex colors for Plotly charts & Folium legend
CLASS_COLORS = {
    0: "#E53935",   # Red
    1: "#43A047",   # Green
    2: "#FBC02D",   # Beige / Yellow
    3: "#1E88E5",   # Blue
    NODATA_VALUE: "#9E9E9E",  # Gray
}

# RGBA tuples (0-255) for raster PNG overlays
CLASS_RGBA = {
    0: (229, 57, 53, 220),
    1: (67, 160, 71, 220),
    2: (251, 192, 45, 200),
    3: (30, 136, 229, 230),
    NODATA_VALUE: (0, 0, 0, 0),  # Transparent
}

# Mapping from Google Dynamic World 9 classes -> 4 project classes
# Dynamic World labels:
# 0: water, 1: trees, 2: grass, 3: flooded_vegetation, 4: crops,
# 5: shrub_and_scrub, 6: built, 7: bare, 8: snow_and_ice (excluded)
DYNAMIC_WORLD_TO_PROJECT = {
    6: 0,  # built -> Built-up
    1: 1,  # trees -> Vegetation
    2: 1,  # grass -> Vegetation
    3: 1,  # flooded_vegetation -> Vegetation
    4: 1,  # crops -> Vegetation
    5: 1,  # shrub_and_scrub -> Vegetation
    7: 2,  # bare -> Barren land
    0: 3,  # water -> Water
}

# ---------------------------------------------------------------------------
# Machine Learning settings
# ---------------------------------------------------------------------------
# Aggregated project-class probability threshold (0.55 ensures Barren land
# and Vegetation in semi-arid Jodhpur retain sufficient reference samples)
DW_CONFIDENCE_THRESHOLD = 0.55
SAMPLES_PER_CLASS = 3000
RANDOM_STATE = 42
RF_PARAMS = {
    "n_estimators": 100,
    "max_depth": 20,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "class_weight": "balanced",
}

# Minimum valid area (m^2) to accept a custom selection (at least ~4 pixels = 1600 m^2)
MIN_SELECTION_AREA_M2 = 1600.0

# ---------------------------------------------------------------------------
# Observation periods
# ---------------------------------------------------------------------------
# Post-monsoon / winter window (Oct-Dec) has low cloud cover in Rajasthan and
# consistent seasonal vegetation, making 2020 vs 2023 comparable.
OBSERVATION_PERIODS = {
    "2020": {
        "label": "2020 (Oct–Dec)",
        "start_date": "2020-10-01",
        "end_date": "2020-12-31",
        "max_cloud_pct": 20,
    },
    "2023": {
        "label": "2023 (Oct–Dec)",
        "start_date": "2023-10-01",
        "end_date": "2023-12-31",
        "max_cloud_pct": 20,
    },
    "latest": {
        "label": "Latest Available",
        "lookback_days": 90,
        "max_cloud_pct": 20,
    },
}


def get_period_output_dir(period_key: str) -> Path:
    """Return the output directory for a given observation period key."""
    return OUTPUTS_DIR / period_key
