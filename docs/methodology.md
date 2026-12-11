# Methodology — Interactive Urban Land Analysis of Jodhpur

## 1. Study Region
The study area covers the urban footprint of **Jodhpur city, Rajasthan, India** (~26.19°N–26.36°N, 72.94°E–73.10°E) rather than the entire rural Jodhpur district.
- **Study boundary:** `data/boundaries/jodhpur.geojson` (documented approximate urban study boundary, v1.0).
- **Localities:** `data/boundaries/localities.geojson` (approximate study regions for Sardarpura, Ratanada, Mandore, Basni, and Chopasni).

## 2. Satellite Data Collection & Preprocessing
- **Dataset:** Sentinel-2 Surface Reflectance (`COPERNICUS/S2_SR_HARMONIZED`) via Google Earth Engine.
- **Observation Windows:**
  - `2020`: October 1 – December 31, 2020 (post-monsoon, low cloud cover).
  - `2023`: October 1 – December 31, 2023 (comparable seasonal window).
  - `latest`: Most recent 90-day window.
- **Cloud & Shadow Masking:** QA60 cloud/cirrus bitmask combined with Scene Classification Layer (`SCL`) exclusion of cloud shadows (3), medium/high clouds (8, 9), thin cirrus (10), and snow (11).
- **Compositing & Grid:** Per-pixel median composite exported in **WGS 84 / UTM Zone 43N (`EPSG:32643`)** at **20 m × 20 m** spatial resolution.
- **Spectral Features (9 total):**
  - Bands: `B2` (Blue), `B3` (Green), `B4` (Red), `B8` (NIR), `B11` (SWIR1), `B12` (SWIR2), scaled by `1 / 10000`.
  - `NDVI = (B8 - B4) / (B8 + B4)` — highlights vegetation.
  - `NDBI = (B11 - B8) / (B11 + B8)` — highlights built-up surfaces.
  - `NDWI = (B3 - B8) / (B3 + B8)` — highlights water bodies.

## 3. Reference Labels & Machine Learning
- **Reference Labels:** Google Dynamic World (`GOOGLE/DYNAMICWORLD/V1`), filtered to pixels with maximum class probability ≥ 0.70 and mapped from 9 original classes into 4 project classes:
  - `0`: Built-up (`built`)
  - `1`: Vegetation (`trees`, `grass`, `flooded_vegetation`, `crops`, `shrub_and_scrub`)
  - `2`: Barren land (`bare`)
  - `3`: Water (`water`)
- **Spatial Block Split:** The raster grid is partitioned into 25 × 25 pixel (500 m × 500 m) blocks, assigning ~80% of blocks to training and ~20% to testing to prevent geographical data leakage between adjacent pixels.
- **Model:** `RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42, class_weight="balanced", n_jobs=-1)`.

## 4. Geographical Area Calculation
1. User-drawn or selected polygons (`EPSG:4326`) are validated and reprojected to `EPSG:32643`.
2. Geometries are intersected with `jodhpur.geojson`; selections outside the boundary are rejected, and partial overlaps are clipped.
3. Pixel area is computed from the raster's affine transform determinant (`|a*e - b*d| = 400 m²` for 20 m pixels).
4. `Area (km²) = Pixel Count × 400 / 1,000,000`.
5. `Percentage (%) = (Class Pixels / Total Selected Rasterized Pixels) × 100`.
6. Unknown/No-Data pixels (`255`) are tracked separately and excluded from Non-Built-up land.

## 5. Historical Change Detection
1. Verifies both rasters share identical CRS, dimensions, and affine transform.
2. Applies a **common valid-pixel mask** (valid in both periods) inside the selected polygon so cloud differences never create artificial growth.
3. Computes area change (`Later - Earlier` in km²) and **percentage-point change** (`Later % - Earlier %`).
4. Identifies newly developed built-up pixels (`Non-Built-up` in `t1` → `Built-up` in `t2`).
