# Implementation Plan — Jodhpur Land Analyzer

## 1. System Architecture
The application uses a **two-stage architecture** so the interactive dashboard stays fast on a standard student laptop:

1. **Offline ML & GIS Stage (`run_pipeline.py`):**
   - Connects to Google Earth Engine (`COPERNICUS/S2_SR_HARMONIZED` + `GOOGLE/DYNAMICWORLD/V1`).
   - Downloads cloud-masked Sentinel-2 median composites on a uniform 20 m × 20 m grid (`EPSG:32643`) for `2020`, `2023`, and `latest`.
   - Computes 9 spectral features (`B2, B3, B4, B8, B11, B12, NDVI, NDBI, NDWI`).
   - Trains a single Scikit-learn `RandomForestClassifier` using 500 m × 500 m spatial block splitting (80% train / 20% test).
   - Saves `models/random_forest.joblib`, `models/model_metrics.json`, and classified GeoTIFFs (`outputs/<period>/classified.tif`).

2. **Interactive Dashboard Stage (`app.py`):**
   - Loads precomputed GeoTIFFs and JSON metadata locally (no repeated GEE downloads or model retraining).
   - Renders Folium maps with Leaflet Draw for custom polygons, predefined locality boundaries, and land-category filters.
   - Dynamically masks the classified raster against any selected polygon in `EPSG:32643` to compute real areas (km²) and percentages.

## 2. Acceptance Criteria
- Real Sentinel-2 imagery collected for 2020, 2023, and latest 90-day window.
- Single Random Forest model trained with spatial block split and genuine evaluation metrics.
- Dynamic polygon selection returns distinct pixel-derived statistics for different regions.
- Historical comparison uses a common valid-pixel mask and reports area change (km²) and percentage-point change (pp).
- Automated `pytest` suite passes for preprocessing, area calculation, change detection, and ML pipeline.
