# Viva Questions & Answers — Jodhpur Land Analyzer

A student-friendly guide of 35 viva questions covering Machine Learning, Remote Sensing, GIS, and the system architecture of **Jodhpur Land Analyzer**.

---

### 1. Project Overview & Problem Statement

**Q1. What problem does your project solve?**
It answers three practical questions about Jodhpur city using real satellite imagery and Machine Learning: **WHERE** (any user-selected area on the map), **HOW MUCH** (percentage and km² of built-up, vegetation, barren land, and water), and **HOW HAS IT CHANGED** (urban expansion and land-cover shifts between historical years).

**Q2. What can a user do in the application?**
A user can zoom/pan an interactive map of Jodhpur, toggle satellite and ML-classified overlays, adjust overlay opacity, filter specific land categories, select predefined localities (like Sardarpura or Basni) or draw any custom polygon/rectangle, compare two historical years, inspect model accuracy, and download CSV, PNG, GeoJSON, and HTML reports.

**Q3. Why did you study Jodhpur city instead of the entire Jodhpur district?**
Jodhpur district is mostly rural Thar Desert. Including the entire district would dilute urban built-up percentages to near-zero and make city-level urban planning analysis meaningless.

**Q4. Why use satellite imagery instead of manual surveys?**
Manual field surveys for an entire city are slow, expensive, and cannot easily reconstruct past years like 2020. Satellite imagery provides consistent, repeatable, city-wide coverage over multiple years.

---

### 2. Satellite Data & Google Earth Engine

**Q5. What is Google Earth Engine (GEE)?**
GEE is a cloud-based geospatial platform by Google that stores petabytes of public satellite imagery (like Sentinel-2) and lets us filter, cloud-mask, and composite imagery on Google's servers before downloading only the small clipped region we need.

**Q6. What is Sentinel-2?**
Sentinel-2 is a pair of European Space Agency (ESA) Earth-observation satellites (`COPERNICUS/S2_SR_HARMONIZED`) that capture multispectral imagery every ~5 days at 10 m to 20 m spatial resolution across visible, Near-Infrared (NIR), and Shortwave Infrared (SWIR) bands.

**Q7. Why did you use Surface Reflectance (`S2_SR_HARMONIZED`) instead of Top-of-Atmosphere (`TOA`)?**
Surface Reflectance is atmospherically corrected, meaning haze and atmospheric scattering are removed so pixel values represent true ground reflectance, which makes multi-year comparisons much more reliable.

**Q8. How did you handle clouds and cloud shadows?**
We used Sentinel-2's `QA60` bitmask (to remove opaque clouds and cirrus) and the Scene Classification Layer (`SCL`) to mask cloud shadows, medium/high-probability clouds, and snow, followed by a per-pixel median composite.

**Q9. Why did you use a median composite over a post-monsoon window (Oct–Dec)?**
A median composite removes residual outliers (like stray cloud edges), and using the same post-monsoon Oct–Dec window for 2020 and 2023 reduces seasonal differences in vegetation and weather.

**Q10. Are the satellite maps in your app live or real-time?**
No. They are precomputed median composites of historical and recent 90-day Sentinel-2 observations, with actual earliest and latest scene dates displayed in the app.

---

### 3. Spectral Indices & Preprocessing

**Q11. Which 6 Sentinel-2 spectral bands did you use?**
`B2` (Blue), `B3` (Green), `B4` (Red), `B8` (Near Infrared), `B11` (Shortwave Infrared 1), and `B12` (Shortwave Infrared 2).

**Q12. What is NDVI and its formula?**
Normalized Difference Vegetation Index: `(B8 - B4) / (B8 + B4)`. Healthy vegetation strongly reflects NIR (`B8`) and absorbs Red (`B4`), giving high positive NDVI values.

**Q13. What is NDBI and its formula?**
Normalized Difference Built-up Index: `(B11 - B8) / (B11 + B8)`. Buildings, roads, and concrete reflect strongly in SWIR1 (`B11`) compared to NIR (`B8`), helping separate built-up land from vegetation.

**Q14. What is NDWI and its formula?**
Normalized Difference Water Index: `(B3 - B8) / (B3 + B8)`. Water reflects Green (`B3`) and absorbs NIR (`B8`), producing positive NDWI values.

**Q15. Why do you handle zero denominators when computing indices?**
In masked or no-data pixels where `B8 + B4 == 0`, dividing by zero produces `Inf` or runtime errors. We safely set those pixels to `NaN` so they are excluded from ML prediction and area statistics.

**Q16. Why resample all bands to a common 20-metre grid?**
Bands B2, B3, B4, B8 are 10 m while B11 and B12 are 20 m. Using a common 20 m grid ensures every pixel aligns identically across all 9 features and all historical years.

**Q17. Why use nearest-neighbor resampling for land-cover labels instead of bilinear?**
Land-cover classes are categorical integers (`0, 1, 2, 3`). Bilinear interpolation would average `0` and `2` into `1`, creating fake vegetation pixels. Nearest-neighbor preserves exact class IDs.

---

### 4. Machine Learning & Dynamic World

**Q18. What is Google Dynamic World?**
Dynamic World (`GOOGLE/DYNAMICWORLD/V1`) is a near-real-time global 10 m land-cover dataset generated by Google from Sentinel-2 imagery. We use high-confidence (≥ 0.70) Dynamic World pixels as **reference training labels** for our own Random Forest model.

**Q19. Did you just display Dynamic World directly as your output?**
No. Dynamic World is only used to sample reference training/testing labels. Our project trains a separate Scikit-learn Random Forest model on the 9 spectral features and never uses Dynamic World probabilities as input features.

**Q20. What is supervised learning?**
Supervised learning trains a model using paired inputs (9 spectral features per pixel) and target labels (the 4 land-cover classes) so it can predict labels for new or unlabelled pixels.

**Q21. What is a Random Forest Classifier?**
An ensemble learning algorithm that builds many independent decision trees (100 trees in our project) on random subsets of data/features and takes a majority vote to classify each pixel.

**Q22. Why did you choose Random Forest instead of a CNN or U-Net?**
Random Forest works directly on tabular pixel features, trains in seconds on a normal student laptop CPU without a GPU, handles small/medium datasets well, and provides clear feature importance scores that are easy to explain.

**Q23. What are training and testing datasets, and why did you use spatial block splitting?**
The training set (80%) teaches the model, and the testing set (20%) evaluates it on unseen data. Instead of random pixel splitting—where adjacent pixels are nearly identical and cause data leakage—we divided the map into 500 m × 500 m blocks and held out entire blocks for testing.

**Q24. Why did you use `class_weight="balanced"`?**
In arid Jodhpur, Water pixels are much rarer than Barren or Built-up pixels. Balanced class weights prevent the model from ignoring minority classes like Water.

**Q25. What is a confusion matrix?**
A table comparing true reference classes (rows) against model-predicted classes (columns), showing where the model is accurate (diagonal) and where it confuses classes (e.g., dry soil vs. built-up).

**Q26. What are Precision, Recall, and F1-score?**
- **Precision:** Out of all pixels predicted as class X, how many were actually X?
- **Recall:** Out of all actual pixels of class X, how many did the model find?
- **F1-score:** The harmonic mean of Precision and Recall.

**Q27. Why is ML training performed offline (`run_pipeline.py`) instead of inside Streamlit?**
Training on thousands of pixels and classifying hundreds of thousands of pixels takes too long for an interactive web click. Precomputing the model and classified GeoTIFFs makes the Streamlit app respond in milliseconds.

---

### 5. GIS, Area Calculation & Historical Comparison

**Q28. What is a Coordinate Reference System (CRS), and why did you use `EPSG:32643`?**
A CRS defines how coordinates map to Earth. `EPSG:4326` uses latitude/longitude degrees (which vary in length and cannot be multiplied for area). `EPSG:32643` (WGS 84 / UTM Zone 43N) is a projected metric CRS in metres covering Jodhpur (72°E–78°E), allowing exact area calculation.

**Q29. How are satellite pixels converted into square kilometres?**
From the raster's affine transform, each 20 m × 20 m pixel has an area of `20 × 20 = 400 m²`. Multiplying the class pixel count by `400 / 1,000,000` converts pixels directly to km².

**Q30. How does custom polygon analysis work when a user draws on the map?**
Folium returns the drawn polygon in `EPSG:4326`. We validate it, reproject it to `EPSG:32643`, clip it to the Jodhpur study boundary, mask the classified GeoTIFF window, count pixels inside the polygon, and compute areas and percentages dynamically.

**Q31. Why do you track Unknown / No-Data pixels separately from Non-Built-up land?**
Unknown pixels (due to cloud masking or missing data) are not confirmed vegetation, barren land, or water. Counting them as non-built-up would artificially deflate built-up percentages.

**Q32. How are historical years compared without cloud-cover bias?**
We apply a **common valid-pixel mask**—only pixels that are valid in *both* observation periods are included in the comparison—so a cloudy pixel in 2020 becoming clear built-up in 2023 is not falsely counted as new construction.

**Q33. What is the difference between percentage-point change and relative percentage growth?**
If built-up share rises from 20% to 30%, that is a **+10 percentage-point** change (`30 - 20`), whereas relative growth is `+50%` (`(30 - 20) / 20`). Our app reports percentage points (`pp`) and km² clearly.

---

### 6. Limitations & Future Scope

**Q34. What are the main limitations of this project?**
1. In arid Jodhpur, bright sandstone, dry soil, and rocky terrain can spectrally resemble concrete/built-up areas at 20 m resolution.
2. Dynamic World labels are model-generated reference labels, not field-verified ground truth.
3. Study and locality boundaries are documented approximations, not official municipal ward boundaries.
4. Coarse 20 m pixels cannot resolve individual small houses or narrow alleys.

**Q35. What improvements can be made in the future?**
Using 10 m pansharpened bands or high-resolution commercial imagery, collecting GPS-verified ground-truth points in Jodhpur, integrating official Jodhpur Nagar Nigam ward boundaries, and adding multi-year time-series trend charts.
