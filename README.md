# Jodhpur Land Analyzer

**Interactive Urban Land Cover Analysis and Change Detection of Jodhpur Using Machine Learning**

A B.Tech Information Technology minor project combining **Sentinel-2 multispectral satellite imagery**, **Google Earth Engine**, **Scikit-learn Random Forest**, and an interactive **Streamlit + Folium + Plotly** dashboard to analyse land cover and historical urban change in **Jodhpur, Rajasthan, India**.

---

## 1. Problem Statement & Objectives
Rapid urbanization in Jodhpur makes it important to measure **where** urban development is occurring, **how much** land is built-up versus vegetated, barren, or water, and **how** land cover has changed over recent years.

Unlike static dashboards with hardcoded numbers, **Jodhpur Land Analyzer** uses genuine Random Forest pixel predictions and real projected-CRS (`EPSG:32643`) area calculations to dynamically analyse any user-drawn polygon, predefined locality, or the entire city.

---

## 2. User-Facing Features
- **Interactive Jodhpur Map:** Pan/zoom Folium map with Sentinel-2 true-color imagery, ML classification overlay, adjustable opacity, and category visibility filters.
- **Entire City & Predefined Localities:** One-click analysis for Entire Jodhpur or approximate locality study regions (Sardarpura, Ratanada, Mandore, Basni, Chopasni).
- **Custom Area Selection:** Draw any rectangle or polygon directly on the map and compute real pixel-derived statistics for that exact region.
- **Historical Comparison:** Compare 2020, 2023, and latest imagery using a common valid-pixel mask, side-by-side maps, grouped bar charts, and newly built-up area highlights.
- **Model Performance:** Inspect actual Random Forest accuracy, precision, recall, F1-score, confusion matrix, and feature importance.
- **Personalized Reports:** Download CSV statistics, cropped classified map PNGs, GeoJSON boundaries, and printable HTML reports.

---

## 3. Technology Stack
- **Language:** Python 3.12 (compatible with 3.11+)
- **Machine Learning:** Scikit-learn (`RandomForestClassifier`), Joblib
- **Satellite & GIS:** Google Earth Engine (`earthengine-api`), Sentinel-2 (`COPERNICUS/S2_SR_HARMONIZED`), Google Dynamic World (`GOOGLE/DYNAMICWORLD/V1`), Rasterio, GeoPandas, Shapely, PyProj
- **Data & Visualization:** NumPy, Pandas, Plotly, Pillow
- **Frontend:** Streamlit, Folium, Streamlit-Folium
- **Testing:** Pytest

---

## 4. Architecture & Data Flow

```text
Offline Pipeline (run_pipeline.py)
  Google Earth Engine (Sentinel-2 + Dynamic World)
        │  cloud/shadow masking, median composite, 20m EPSG:32643
        ▼
  Preprocessing (NDVI, NDBI, NDWI + 6 bands = 9 features)
        │  spatial block split (80% train / 20% test)
        ▼
  Random Forest Training ──► models/random_forest.joblib + model_metrics.json
        │
        ▼
  Raster Classification  ──► outputs/<period>/classified.tif + metadata.json

Interactive App (app.py)
  User draws polygon / picks locality
        │  reproject EPSG:4326 -> EPSG:32643, clip to study boundary
        ▼
  Mask classified.tif ──► Pixel count × 400 m² ──► Area (km²), Charts & Reports
```

---

## 5. Folder Structure

```text
jodhpur-land-analyzer/
├── app.py                     # Streamlit 4-tab interactive dashboard
├── run_pipeline.py            # Offline GEE download, RF training & classification
├── config.py                  # Paths, CRS, bands, classes, observation periods
├── requirements.txt           # Python dependencies
├── pytest.ini                 # Pytest configuration
├── src/
│   ├── data_collection.py     # GEE Sentinel-2 & Dynamic World downloaders
│   ├── preprocessing.py       # Spectral indices & nearest-neighbor alignment
│   ├── train_model.py         # Spatial block split & Random Forest evaluation
│   ├── classification.py      # Batch raster classification & PNG preview
│   ├── area_analysis.py       # Dynamic polygon masking & km² area calculation
│   ├── change_detection.py    # Common valid-pixel historical comparison
│   ├── map_utils.py           # Folium map & EPSG:4326 raster overlays
│   └── report_utils.py        # CSV, PNG, GeoJSON & HTML report exports
├── data/
│   └── boundaries/
│       ├── jodhpur.geojson    # Approximate Jodhpur urban study boundary
│       └── localities.geojson # Approximate locality study regions
├── models/                    # Saved Random Forest model & evaluation JSON
├── outputs/                   # Precomputed GeoTIFFs & metadata per period
├── tests/                     # Pytest automated test suite
└── docs/                      # Implementation plan, methodology & viva Q&A
```

---

## 6. Setup & Execution

### Step 1: Create Virtual Environment & Install Dependencies
**macOS / Linux:**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Step 2: Google Earth Engine Authentication
1. Register for Google Earth Engine at https://earthengine.google.com/signup/
2. Create or select a Google Cloud Project with the Earth Engine API enabled.
3. Authenticate in your terminal:
   ```bash
   earthengine authenticate
   earthengine set_project YOUR_GCP_PROJECT_ID
   ```
   *(Or set `export EE_PROJECT=YOUR_GCP_PROJECT_ID` on macOS/Linux / `$env:EE_PROJECT="YOUR_GCP_PROJECT_ID"` on Windows.)*

### Step 3: Run the Offline Data & ML Pipeline
```bash
python run_pipeline.py
```
This downloads Sentinel-2 imagery and Dynamic World reference labels for `2020`, `2023`, and `latest`, trains the Random Forest model, and generates classified GeoTIFFs in `outputs/`.

### Step 4: Launch the Interactive Dashboard
```bash
streamlit run app.py
```
*(After `run_pipeline.py` completes once, `app.py` runs completely from local files without needing repeated Earth Engine calls.)*

### Step 5: Run Automated Tests
```bash
pytest -v
```

---

## 7. Known Limitations & Disclosures
- **Approximate Boundaries:** `jodhpur.geojson` and `localities.geojson` are documented approximate urban study boundaries, not official municipal ward boundaries.
- **Reference Labels:** Model metrics reflect agreement with Google Dynamic World (`GOOGLE/DYNAMICWORLD/V1`, confidence ≥ 0.70), which are model-generated reference labels rather than independently verified field ground truth.
- **Arid Terrain Confusion:** Dry soil, sandstone, and rocky outcrops in Jodhpur can occasionally resemble built-up surfaces at 20 m resolution.
- **Physical Land Cover Only:** Outputs estimate surface cover and do not represent land ownership, property availability, or legal construction rights.
