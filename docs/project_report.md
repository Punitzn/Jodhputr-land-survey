# INTERACTIVE URBAN LAND COVER ANALYSIS AND CHANGE DETECTION OF JODHPUR USING MACHINE LEARNING

**Project Report Submitted in Partial Fulfilment of the Requirements for the Degree of**

### Bachelor of Engineering
### in
### Information Technology

*Submitted by*
- Punit Jain (Roll No. 24UITE5040)
- Prashant Singh (Roll No. 24UITE5037)

*Under the Supervision of*
**Dr. Simran Choudhary**
Assistant Professor

**Department of Computer Science and Engineering**
**MBM University, Jodhpur**
**December, 2026**

---

## CERTIFICATE

**Department of Computer Science & Engineering**
**MBM University, Ratanada, Jodhpur, Rajasthan, India – 342011**

This is to certify that the project report entitled **"Interactive Urban Land Cover Analysis and Change Detection of Jodhpur Using Machine Learning"** is submitted by **Mr. Punit Jain (Roll No.: 24UITE5040; Enrolment No.: J23U599042)** and **Mr. Prashant Singh (Roll No.: 24UITE5037; Enrolment No.: J23U315209)** to the Department of Computer Science & Engineering, MBM University, Jodhpur, for the partial fulfilment of the requirements for the degree of **Bachelor of Engineering in Information Technology**.

The work presented in this report has been carried out by the students under my supervision and guidance. To the best of my knowledge, this work has not been submitted elsewhere for the award of any other degree or diploma.

The project work, in my opinion, has reached the standard fulfilling the requirements for the degree of Bachelor of Engineering in accordance with the regulations of the University.

| | |
| :--- | :--- |
| **Dr. Simran Choudhary**<br>Assistant Professor<br>(Supervisor) | **Prof. N. C. Barwar**<br>(Head of Department) |

*Page ii*

---

## DECLARATION

We, **Punit Jain** and **Prashant Singh**, hereby declare that this project titled **"Interactive Urban Land Cover Analysis and Change Detection of Jodhpur Using Machine Learning"** is a record of original work done by us under the supervision and guidance of **Dr. Simran Choudhary**.

We further certify that this work has not formed the basis for the award of the Degree/Diploma/Associateship/Fellowship or similar recognition to any candidate of any university and no part of this report is reproduced as it is from any other source without appropriate reference and permission.

| Signature of Student | Signature of Student |
| :--- | :--- |
| **(Punit Jain)**<br>7th Semester, Information Technology<br>Enroll. – J23U599042<br>Roll No. – 24UITE5040 | **(Prashant Singh)**<br>7th Semester, Information Technology<br>Enroll. – J23U315209<br>Roll No. – 24UITE5037 |

*Page iii*

---

## ACKNOWLEDGEMENT

We would like to express our sincere gratitude to our project supervisor, **Dr. Simran Choudhary**, Assistant Professor, Department of Computer Science & Engineering, MBM University, Jodhpur, for her continuous guidance, valuable feedback, and encouragement throughout the development of this minor project.

We are deeply thankful to **Prof. N. C. Barwar**, Head of the Department of Computer Science & Engineering, MBM University, Jodhpur, for providing the academic environment and resources required to complete this work successfully.

We also acknowledge the European Space Agency (ESA) Copernicus programme for open Sentinel-2 multispectral satellite data, Google Earth Engine for cloud-based geospatial processing, and Google Dynamic World for open reference land-cover labels, which made genuine satellite-based analysis possible on standard student hardware. Finally, we thank our classmates and families for their constant support.

*Page iv*

---

## ABSTRACT

Rapid urbanization in arid cities such as Jodhpur, Rajasthan demands accessible, accurate tools to monitor land-cover distribution and urban expansion. Traditional field surveys are expensive, slow, and cannot easily reconstruct historical changes, while static satellite dashboards lack region-specific interactivity.

This project presents **Jodhpur Land Analyzer**, an interactive web-based Machine Learning and Geographical Information System (GIS) application built using Python, Scikit-learn, Google Earth Engine, Rasterio, Folium, Plotly, and Streamlit. The system uses a two-stage architecture: an offline pipeline collects cloud-masked **Sentinel-2 Surface Reflectance (`COPERNICUS/S2_SR_HARMONIZED`)** median composites at 20 m resolution across three observation periods (**2020 Oct–Dec**, **2023 Oct–Dec**, and **Latest 2026**), derives spectral indices (**NDVI, NDBI, NDWI**), and trains a unified **Random Forest Classifier** using **500 m × 500 m spatial block splitting** against aggregated **Google Dynamic World (`GOOGLE/DYNAMICWORLD/V1`)** reference labels—achieving **87.66% accuracy** across 5,592 held-out test pixels.

In the interactive stage, users can inspect **Entire Jodhpur (249.593 km²)**, select predefined localities (Sardarpura, Ratanada, Mandore, Basni, Chopasni), or draw custom polygons directly on the map. Selected polygons are reprojected to **WGS 84 / UTM Zone 43N (`EPSG:32643`)** to compute exact areas in km², category percentages, historical changes using a common valid-pixel mask, and downloadable CSV, PNG, GeoJSON, and HTML reports.

*Page v*

---

## CONTENTS

1. **Chapter 1: Introduction to Project** .............................................................. 1
   - 1.1 Project Description & Motivation ......................................................... 1
   - 1.2 Problem Statement & Need of Project .................................................... 2
   - 1.3 Objectives & Project Scope .................................................................. 2
   - 1.4 User Characteristics & Report Organization ............................................. 3
2. **Chapter 2: Requirement Modelling** ........................................................... 4
   - 2.1 Functional Requirements ..................................................................... 4
   - 2.2 Non-Functional Requirements ............................................................. 5
   - 2.3 Hardware & Software Deployment Environment ........................................ 5
3. **Chapter 3: System Design** ..................................................................... 7
   - 3.1 Two-Stage System Architecture ............................................................ 7
   - 3.2 Satellite Data Collection & Preprocessing Design ...................................... 8
   - 3.3 Machine Learning Pipeline & Spatial Block Split ..................................... 9
   - 3.4 Dynamic Geographical Area & Change Detection Algorithms ....................... 10
   - 3.5 Testing Strategy ............................................................................ 11
4. **Chapter 4: Project Implementation** ......................................................... 12
   - 4.1 Technology Stack & Development Environment ......................................... 12
   - 4.2 Module-Level Implementation ............................................................. 13
   - 4.3 Error & Resolution Log ..................................................................... 14
   - 4.4 Experimental Results & Observations .................................................... 15
   - 4.5 Installation & Execution Steps ............................................................ 17
5. **Chapter 5: Conclusion & Future Work** .................................................... 18
   - 5.1 Conclusion & Key Findings ................................................................ 18
   - 5.2 Limitations .................................................................................. 18
   - 5.3 Future Work ................................................................................. 19
6. **References** ..................................................................................... 20
7. **Appendix I: Project Directory Structure** ................................................... 21

*Page vi*

---

## LIST OF FIGURES

- **Fig 1.1:** Study Region — Jodhpur Urban Study Boundary (`jodhpur.geojson`) ................. 1
- **Fig 3.1:** Two-Stage System Architecture (Offline ML Pipeline & Interactive App) ............ 7
- **Fig 4.1:** Jodhpur Land Analyzer — Welcoming Hero & Interactive Map Workspace ............. 15
- **Fig 4.2:** Confusion Matrix & Feature Importance of Trained Random Forest Model ........... 16

*Page vii*

---

## LIST OF TABLES

- **Table 2.1:** Hardware and Software Deployment Environment .................................... 6
- **Table 3.1:** Sentinel-2 Spectral Bands and Derived Indices Used as ML Features .............. 8
- **Table 3.2:** Mapping from Google Dynamic World Classes to Project Classes ................. 9
- **Table 4.1:** Satellite Observation Periods Collected via Google Earth Engine ................ 15
- **Table 4.2:** Random Forest Evaluation Metrics (Spatial Block Test Set, n = 5,592) ......... 16
- **Table 4.3:** Entire Jodhpur Land-Cover Distribution (2020, 2023, Latest) .................. 16
- **Table 4.4:** Locality-Level Built-up Comparison (2020 vs. Latest) .......................... 17

*Page viii*

---

# Chapter 1: Introduction to Project

## 1.1 Project Description & Motivation

Urban growth in Indian cities such as **Jodhpur, Rajasthan** is transforming agricultural fields, open arid scrubland, and peri-urban belts into dense residential, commercial, and industrial zones. Understanding how much of a city is occupied by built-up infrastructure versus vegetation, barren land, and water bodies is essential for municipal planning, water conservation, heat-island mitigation, and sustainable infrastructure development.

**Jodhpur Land Analyzer** is an interactive Machine Learning and Remote Sensing application designed to answer three core geographical questions for any user-selected region in Jodhpur city:
1. **WHERE:** Which geographical area does the user want to analyse?
2. **HOW MUCH:** What area (in km²) and percentage of the selected region is occupied by Built-up land, Vegetation, Barren land, and Water?
3. **HOW HAS IT CHANGED:** How has land coverage changed between two different historical observation periods?

Unlike static dashboards that display pre-calculated numbers, this application runs genuine Random Forest pixel predictions on multispectral **Sentinel-2** satellite imagery and performs dynamic geographical masking in a projected metric coordinate system (**EPSG:32643**).

## 1.2 Problem Statement & Need of Project

- **Limitations of Manual Surveys:** Ground-based urban land surveys are slow, expensive, and cannot easily reconstruct historical land cover from past years (e.g., 2020 vs. 2023).
- **Limitations of Static Dashboards:** Many student dashboards show fixed screenshots or hardcoded percentages that do not respond when a user selects a specific neighbourhood.
- **Need for Accessible GIS + ML Tools:** Commercial GIS suites are complex and expensive. There is a need for a lightweight, open-source Python tool that runs smoothly on an ordinary student laptop while using genuine satellite data and mathematically accurate area calculations.

## 1.3 Objectives & Project Scope

The key objectives of this minor project are:
1. Define a documented urban study boundary for Jodhpur city (`data/boundaries/jodhpur.geojson`) rather than diluting urban metrics across the entire rural Jodhpur district.
2. Collect cloud-masked Sentinel-2 Surface Reflectance (`COPERNICUS/S2_SR_HARMONIZED`) composites for **2020**, **2023**, and **Latest** observation windows via Google Earth Engine.
3. Train a Scikit-learn **Random Forest Classifier** using 9 spectral features and spatially separated training/testing blocks against Google Dynamic World reference labels.
4. Build an interactive **Streamlit + Folium + Plotly** web application supporting entire-city analysis, predefined localities, custom polygon drawing, category visibility filters, historical change detection, and downloadable reports (CSV, PNG, GeoJSON, HTML).

## 1.4 User Characteristics & Report Organization

The application is designed for students, researchers, and urban planners with no prior GIS software experience. The remainder of this report is organized as follows: **Chapter 2** details functional and non-functional requirements; **Chapter 3** presents the two-stage system architecture, ML pipeline, and area calculation formulas; **Chapter 4** documents implementation, bug resolution, and real experimental results; and **Chapter 5** concludes with key findings and future scope.

---

# Chapter 2: Requirement Modelling

## 2.1 Functional Requirements

1. **Interactive Geographical Map:** Display a pan/zoom Folium map centered on Jodhpur (`26.2389° N, 73.0243° E`) with Sentinel-2 true-color imagery, ML classification overlay, opacity slider, and study boundary outline.
2. **Entire City Analysis:** Compute total area (km²), valid classified area, per-category area & percentage, and Built-up to Non-Built-up ratio across Jodhpur (`249.593 km²`).
3. **Custom Polygon Selection:** Allow users to draw arbitrary polygons directly on the map, validate and clip coordinates to the study boundary, and compute real pixel-derived statistics for that exact region.
4. **Predefined Locality Selection:** Provide one-click analysis for approximate locality regions: Sardarpura, Ratanada, Mandore, Basni, and Chopasni.
5. **Land Category Visual Filters:** Toggle visibility of Built-up, Vegetation, Barren land, and Water layers on the map without altering underlying statistics.
6. **Historical Land-Cover Comparison:** Compare any two observation periods (`2020`, `2023`, `latest`) using a common valid-pixel mask, side-by-side maps, percentage-point (`pp`) deltas, grouped bar charts, and newly built-up pixel highlights.
7. **Model Performance Inspection:** Display actual Random Forest accuracy, precision, recall, F1-score, confusion matrix, and feature importance.
8. **Personalized Report Exports:** Download CSV statistics, cropped classified map PNGs, GeoJSON boundaries, and printable HTML reports.

## 2.2 Non-Functional Requirements

- **Responsiveness:** Precomputed classified GeoTIFFs ensure interactive map masking and chart updates complete in under 1 second on a standard laptop CPU (no GPU required).
- **Accuracy & Geographical Rigor:** All area calculations must use projected metric coordinates (`EPSG:32643`) rather than latitude/longitude degrees, and historical comparisons must exclude pixels cloudy in either period.
- **Transparency:** Clearly disclose approximate boundaries, actual satellite acquisition dates, and Dynamic World reference-label limitations.

## 2.3 Hardware & Software Deployment Environment

**Table 2.1: Hardware and Software Deployment Environment**

| Component | Specification |
| :--- | :--- |
| **Operating System** | macOS / Windows 10–11 / Linux |
| **Processor & RAM** | Standard Dual/Quad-core CPU, 8 GB RAM (No GPU required) |
| **Language & Environment** | Python 3.12 (`venv` virtual environment) |
| **Machine Learning** | Scikit-learn (`RandomForestClassifier`), Joblib, NumPy, Pandas |
| **Satellite & GIS** | Google Earth Engine API, Rasterio, GeoPandas, Shapely, PyProj |
| **Frontend & Visualization** | Streamlit, Folium, Streamlit-Folium (Leaflet Draw), Plotly, Pillow |
| **Testing** | Pytest (20 automated unit & integration tests) |

---

# Chapter 3: System Design

## 3.1 Two-Stage System Architecture

To keep the interactive dashboard fast and avoid repeated Earth Engine downloads or model retraining on every user click, the system separates offline processing from interactive analysis:

```text
STAGE 1: OFFLINE ML & GIS PIPELINE (run_pipeline.py)
  Google Earth Engine (Sentinel-2 SR + Dynamic World)
        │  Cloud/shadow masking (QA60 + SCL), median composite, 20 m EPSG:32643
        ▼
  Preprocessing (6 spectral bands + NDVI, NDBI, NDWI = 9 features)
        │  500 m x 500 m spatial block split (80% train / 20% test)
        ▼
  Random Forest Training  ──►  models/random_forest.joblib + model_metrics.json
        │
        ▼
  Batch Raster Prediction ──►  outputs/<period>/classified.tif + metadata.json

STAGE 2: INTERACTIVE DASHBOARD (app.py)
  User draws polygon / selects locality (EPSG:4326)
        │  Reproject to EPSG:32643 & clip to jodhpur.geojson
        ▼
  Windowed Raster Masking ──►  Pixel count x 400 m²  ──►  KPIs, Charts & Reports
```

**Fig 3.1: Two-Stage System Architecture of Jodhpur Land Analyzer**

## 3.2 Satellite Data Collection & Preprocessing Design

Imagery is collected from `COPERNICUS/S2_SR_HARMONIZED` over Jodhpur (`~26.19°N–26.36°N, 72.94°E–73.10°E`) during post-monsoon/winter windows (Oct–Dec for 2020 and 2023; recent 90-day window for Latest) with scene cloud cover `< 20%`. Per-pixel cloud and shadow masking combines `QA60` (bits 10 and 11) and Scene Classification Layer (`SCL` excluding shadow=3, clouds=8/9/10, snow=11), followed by median compositing at **20 m × 20 m** resolution in **EPSG:32643**.

**Table 3.1: Sentinel-2 Spectral Bands and Derived Indices Used as ML Features**

| Feature | Description / Formula | Primary Role |
| :--- | :--- | :--- |
| `B2, B3, B4` | Blue, Green, Red surface reflectance (`/ 10000`) | True-color & urban/soil reflectance |
| `B8` | Near Infrared (NIR) reflectance (`/ 10000`) | Vegetation & water separation |
| `B11, B12` | Shortwave Infrared 1 & 2 (`/ 10000`) | Built-up, rock, and dry soil separation |
| `NDVI` | `(B8 - B4) / (B8 + B4)` | Identifies Vegetation |
| `NDBI` | `(B11 - B8) / (B11 + B8)` | Identifies Built-up surfaces |
| `NDWI` | `(B3 - B8) / (B3 + B8)` | Identifies Water bodies |

## 3.3 Machine Learning Pipeline & Spatial Block Split

Reference labels are extracted from **Google Dynamic World (`GOOGLE/DYNAMICWORLD/V1`)** and mapped into four project classes (Table 3.2). To prevent spatial autocorrelation (where adjacent pixels leak across train and test sets), the raster grid is divided into **25 × 25 pixel (500 m × 500 m) spatial blocks**, holding out ~20% of entire blocks for testing. A single unified `RandomForestClassifier` (`n_estimators=100`, `max_depth=20`, `class_weight="balanced"`, `random_state=42`) is trained across all three periods so historical comparisons remain consistent.

**Table 3.2: Mapping from Google Dynamic World Classes to Project Classes**

| Project Class ID | Project Category | Dynamic World Source Classes |
| :--- | :--- | :--- |
| `0` | Built-up | `built` |
| `1` | Vegetation | `trees`, `grass`, `flooded_vegetation`, `crops`, `shrub_and_scrub` |
| `2` | Barren land | `bare` |
| `3` | Water | `water` |
| `255` | Unknown / No-Data | `snow_and_ice`, masked clouds, or confidence `< 0.55` |

## 3.4 Dynamic Geographical Area & Change Detection Algorithms

1. **Area Calculation (`src/area_analysis.py`):**
   - Validates user geometry and reprojects `EPSG:4326` → `EPSG:32643`.
   - Intersects with `jodhpur.geojson`; rejects selections outside the boundary or smaller than `1,600 m²` (4 pixels).
   - Computes pixel area from the affine transform determinant: `|a·e - b·d| = 400 m²`.
   - $\text{Area (km}^2\text{)} = \frac{\text{Pixels} \times 400}{1,000,000}$, and $\text{Share (\%)} = \frac{\text{Class Pixels}}{\text{Total Selected Pixels}} \times 100$.
   - Unknown (`255`) pixels are tracked separately and excluded from Non-Built-up land.
2. **Historical Change Detection (`src/change_detection.py`):**
   - Verifies identical CRS, dimensions, and affine transforms between `t1` and `t2`.
   - Applies a **common valid-pixel mask** (valid in both periods) so cloud cover differences never create artificial expansion.
   - Reports area change (`t2 - t1` in km²) and **percentage-point change** (`t2% - t1%` in `pp`), plus newly built-up transition area (`Non-Built-up` → `Built-up`).

## 3.5 Testing Strategy

An automated **Pytest** suite (`tests/`) verifies:
- `test_preprocessing.py`: Zero-denominator safety, NDVI/NDBI/NDWI values, reflectance scaling, feature order, nearest-neighbor resampling.
- `test_area_analysis.py`: Exact `0.04 km²` / `40%` synthetic 10×10 grid test, subset masking, boundary clipping, out-of-bounds/too-small/empty error handling.
- `test_change_detection.py`: Common valid-pixel masking, percentage-point deltas, identical-year comparison, alignment errors.
- `test_classification.py` & `test_boundary_serialization.py`: Spatial block split, end-to-end RF training/classification, GeoJSON serialization.

---

# Chapter 4: Project Implementation

## 4.1 Technology Stack & Development Environment

The project was implemented in **Python 3.12** inside a local `.venv` virtual environment, managed in VS Code with `requirements.txt` and `pytest.ini`. All satellite rasters (`outputs/`) and trained model artifacts (`models/`) are cached locally so the web application runs offline after initial data collection.

## 4.2 Module-Level Implementation

- `config.py` — Centralizes paths, CRS (`EPSG:4326` / `EPSG:32643`), spectral bands, class palette, and observation periods.
- `run_pipeline.py` — Orchestrates Earth Engine downloads (with caching), spatial-block RF training, and batch GeoTIFF classification.
- `src/data_collection.py` — Queries GEE Sentinel-2 & Dynamic World, masks clouds, downloads GeoTIFFs with retry logic, and records scene dates in `metadata.json`.
- `src/preprocessing.py` — Computes safe spectral indices and nearest-neighbor categorical alignment.
- `src/train_model.py` & `src/classification.py` — Trains/evaluates the Random Forest model and classifies full rasters in batches (`NoData=255`).
- `src/area_analysis.py` & `src/change_detection.py` — Performs dynamic polygon masking, metric area calculation, and common-mask historical comparison.
- `src/map_utils.py` & `src/report_utils.py` — Renders `EPSG:4326` Folium overlays with Leaflet Draw, and generates CSV, PNG, GeoJSON, and HTML downloads.
- `app.py` — Implements the 4-tab Streamlit dashboard styled using the Google Stitch design system (`Plus Jakarta Sans`, `Inter`, `JetBrains Mono`, `#005EA4` primary accent).

## 4.3 Error & Resolution Log

1. **Earth Engine `nodata=0` Collision:** GEE exported `uint8` Dynamic World GeoTIFFs with `nodata=0`, which collided with `Built-up = 0` and erased Built-up samples. *Resolution:* Exported as `Int16` with `.unmask(255)` and ignored `src_nodata == 0` during alignment.
2. **Dynamic World Vegetation Sub-Class Split:** Individual sub-classes (`trees, grass, crops, shrub, flooded`) fell below `0.70` in arid Jodhpur. *Resolution:* Aggregated the 5 vegetation probabilities before thresholding at `0.55`.
3. **GeoJSON `Timestamp` Serialization Crash:** GeoPandas parsed `"date"` in `jodhpur.geojson` as a `Timestamp`, crashing `gdf.to_json()`. *Resolution:* Loaded GeoJSON directly with `json.load()` and added regression tests.
4. **Map Scroll & Drawing UX:** Disabled `scroll_wheel_zoom` (retaining trackpad pinch-zoom), removed the glitchy rectangle/trash tools in favour of clean single-polygon replacement, and switched `<style>` injection to `st.html()` to prevent CommonMark raw-CSS leaks.

## 4.4 Experimental Results & Observations

**Table 4.1: Satellite Observation Periods Collected via Google Earth Engine**

| Period Key | Window Label | Scenes | Earliest Scene | Latest Scene | Resolution |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `2020` | 2020 (Oct–Dec) | 59 | 2020-10-04 | 2020-12-28 | 20 m |
| `2023` | 2023 (Oct–Dec) | 60 | 2023-10-04 | 2023-12-28 | 20 m |
| `latest` | Latest Available | 73 | 2026-09-03 | 2026-11-27 | 20 m |

**Table 4.2: Random Forest Evaluation Metrics (Spatial Block Test Set, n = 5,592)**

| Metric / Class | Precision | Recall | F1-Score | Support (Pixels) |
| :--- | :--- | :--- | :--- | :--- |
| **Built-up** | 0.8925 | 0.8167 | 0.8529 | 1,800 |
| **Vegetation** | 0.7650 | 0.9094 | 0.8310 | 1,800 |
| **Barren land** | 0.8667 | 0.0677 | 0.1256 | 192 |
| **Water** | 0.9955 | 0.9900 | 0.9928 | 1,800 |
| **Overall / Weighted** | **88.37%** | **87.66%** | **86.59%** | **5,592 (Acc: 87.66%)** |

**Table 4.3: Entire Jodhpur Land-Cover Distribution (Total Area = 249.593 km² / 623,982 Pixels)**

| Category | 2020 Area (km²) & % | 2023 Area (km²) & % | Latest Area (km²) & % |
| :--- | :--- | :--- | :--- |
| **Built-up** | 131.505 km² (52.69%) | 123.926 km² (49.65%) | 135.640 km² (54.34%) |
| **Vegetation** | 112.640 km² (45.13%) | 120.368 km² (48.23%) | 108.029 km² (43.28%) |
| **Barren land** | 2.244 km² (0.90%) | 2.438 km² (0.98%) | 3.744 km² (1.50%) |
| **Water** | 3.203 km² (1.28%) | 2.861 km² (1.15%) | 2.180 km² (0.87%) |

**Table 4.4: Locality-Level Built-up Comparison (2020 vs. Latest)**

| Region | Total Area (km²) | 2020 Built-up | Latest Built-up | Change (pp / km²) |
| :--- | :--- | :--- | :--- | :--- |
| **Entire Jodhpur** | 249.593 km² | 52.69% (131.505 km²) | 54.34% (135.640 km²) | +1.66 pp (+4.134 km²) |
| **Sardarpura** | 6.366 km² | 86.5% (5.506 km²) | 91.2% (5.807 km²) | +4.73 pp (+0.301 km²) |
| **Mandore** | 11.614 km² | 57.2% (6.647 km²) | 54.3% (6.303 km²) | -2.97 pp (-0.344 km²) |

All **20/20** automated `pytest` tests passed, and end-to-end browser QA confirmed zero runtime or console errors.

## 4.5 Installation & Execution Steps

```bash
# 1. Activate virtual environment & install dependencies
source .venv/bin/activate
pip install -r requirements.txt

# 2. Authenticate Earth Engine (only needed for fresh downloads)
earthengine authenticate
earthengine set_project jodhpur-land-analyzer
python run_pipeline.py

# 3. Launch dashboard & run automated tests
streamlit run app.py
pytest -v
```

---

# Chapter 5: Conclusion & Future Work

## 5.1 Conclusion & Key Findings

**Jodhpur Land Analyzer** successfully demonstrates an end-to-end, student-maintainable Remote Sensing and Machine Learning system. Using real Sentinel-2 imagery and a spatially validated Random Forest classifier (**87.66% accuracy**), the application dynamically quantifies Jodhpur's urban land cover (**54.34%** Built-up in Latest imagery vs. **52.69%** in 2020) and reveals localized urban densification (e.g., Sardarpura reaching **91.2%** built-up).

## 5.2 Limitations

1. **Arid Spectral Confusion:** At 20 m resolution, bright sandstone rooftops and dry rocky terrain in Jodhpur share similar spectral signatures, reflected in lower recall for Barren land.
2. **Model-Generated Reference Labels:** Dynamic World labels are machine-generated rather than GPS-verified field ground truth.
3. **Approximate Study Boundaries:** `jodhpur.geojson` and `localities.geojson` are documented urban approximations, not official municipal ward boundaries.

## 5.3 Future Work

- Integrate official Jodhpur Nagar Nigam ward boundaries when publicly available.
- Incorporate 10 m pansharpened Sentinel-2 bands and field-collected GPS ground-truth validation points.
- Add multi-year time-series trend graphs across 5–10 years of archived Sentinel-2 observations.

---

# References

[1] Google Earth Engine, "Earth Engine Data Catalog: COPERNICUS/S2_SR_HARMONIZED," Google Developers, 2026. [Online]. Available: https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED

[2] C. F. Brown et al., "Dynamic World, Near real-time global 10 m land use land cover mapping," *Scientific Data*, vol. 9, no. 251, 2022.

[3] L. Breiman, "Random Forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.

[4] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

[5] S. Gillies et al., "Rasterio: Geospatial raster I/O for Python programmers," Mapbox, 2026. [Online]. Available: https://rasterio.readthedocs.io/

[6] Streamlit Inc., "Streamlit Documentation," 2026. [Online]. Available: https://docs.streamlit.io/

---

# Appendix I: Project Directory Structure

```text
jodhpur-land-analyzer/
├── app.py                     # Interactive 4-tab Streamlit dashboard
├── run_pipeline.py            # Offline GEE collection, RF training & classification
├── config.py                  # Project paths, CRS, bands, classes & periods
├── requirements.txt           # Python package dependencies
├── pytest.ini                 # Pytest configuration
├── src/
│   ├── data_collection.py     # GEE Sentinel-2 & Dynamic World downloaders
│   ├── preprocessing.py       # Spectral indices & nearest-neighbor alignment
│   ├── train_model.py         # Spatial block split & Random Forest evaluation
│   ├── classification.py      # Batch raster prediction & PNG preview
│   ├── area_analysis.py       # Dynamic polygon masking & km² area calculation
│   ├── change_detection.py    # Common valid-pixel historical comparison
│   ├── map_utils.py           # Folium map & EPSG:4326 overlays
│   └── report_utils.py        # CSV, PNG, GeoJSON & HTML report generators
├── data/boundaries/           # jodhpur.geojson & localities.geojson
├── models/                    # random_forest.joblib & model_metrics.json
├── outputs/                   # 2020/, 2023/, latest/ GeoTIFFs & metadata
├── tests/                     # 20 automated Pytest unit & integration tests
└── docs/                      # methodology.md, viva_questions.md, project_report.md
```
