"""Jodhpur Land Analyzer — Interactive Streamlit Dashboard.

Provides four main tabs:
1. Explore & Analyse: Interactive Folium map, custom polygon drawing,
   predefined localities, land category filters, Plotly charts, and downloads.
2. Historical Comparison: Side-by-side maps, common valid-pixel change
   detection, grouped bar chart, and comparison CSV export.
3. Model Performance: Actual Random Forest metrics, confusion matrix,
   feature importance, and student-friendly explanations.
4. About & Methodology: Data sources, formulas, boundary disclosure, and limitations.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

import geopandas as gpd
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from shapely.geometry import shape as shapely_shape
import streamlit as st
from streamlit_folium import st_folium

import config
from src.area_analysis import AreaAnalysisError, analyze_polygon_area
from src.change_detection import compare_periods
from src.map_utils import (
    build_classified_overlay,
    build_newly_built_overlay,
    build_satellite_rgb_overlay,
    create_jodhpur_map,
)
from src.report_utils import (
    build_area_csv_bytes,
    build_comparison_csv_bytes,
    build_printable_html_report,
    build_region_geojson_bytes,
    render_selected_map_png_bytes,
)

# ---------------------------------------------------------------------------
# Page configuration & minimal styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Jodhpur Land Analyzer",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.html(
    """
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&family=Plus+Jakarta+Sans:wght@600;700&display=swap" rel="stylesheet">
    <style>
      html { scroll-behavior: smooth; }
      body, .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        background-color: #F8FAFC;
        color: #0F172A;
      }
      .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2.5rem;
        max-width: 1320px;
      }
      @keyframes fadeSlideUp {
        from { opacity: 0; transform: translateY(14px); }
        to   { opacity: 1; transform: translateY(0); }
      }
      .animate-fade-up {
        animation: fadeSlideUp 0.45s cubic-bezier(0.2, 0, 0, 1) both;
      }
      .animate-delay-1 { animation-delay: 80ms; }
      .animate-delay-2 { animation-delay: 160ms; }
      .animate-delay-3 { animation-delay: 240ms; }
      @media (prefers-reduced-motion: reduce) {
        .animate-fade-up { animation: none; }
      }
      .stitch-hero {
        background-color: #FFFFFF;
        background-image:
          linear-gradient(to right, rgba(226, 232, 240, 0.55) 1px, transparent 1px),
          linear-gradient(to bottom, rgba(226, 232, 240, 0.55) 1px, transparent 1px),
          radial-gradient(circle at 82% 24%, rgba(30, 136, 229, 0.08), transparent 42%);
        background-size: 36px 36px, 36px 36px, 100% 100%;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.5rem 1.75rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
      }
      .hero-top-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        margin-bottom: 1rem;
      }
      .brand-badge {
        font-size: 0.78rem;
        font-weight: 600;
        background: #EAF1FF;
        color: #005EA4;
        border: 1px solid #DCE3F0;
        padding: 4px 10px;
        border-radius: 999px;
      }
      .spec-pill {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        color: #475569;
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        padding: 4px 12px;
        border-radius: 999px;
      }
      .spec-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #43A047;
        display: inline-block;
      }
      .hero-main {
        display: flex;
        flex-wrap: wrap;
        align-items: flex-end;
        justify-content: space-between;
        gap: 16px;
        margin-bottom: 1.2rem;
      }
      .hero-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 2.1rem;
        font-weight: 700;
        letter-spacing: -0.6px;
        color: #0F172A;
        margin: 0;
        line-height: 1.15;
      }
      .hero-subtitle {
        font-size: 0.96rem;
        font-weight: 600;
        color: #005EA4;
        margin-top: 0.3rem;
      }
      .hero-desc {
        font-size: 0.92rem;
        color: #475569;
        margin-top: 0.3rem;
        max-width: 680px;
      }
      .hero-cta {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: #005EA4;
        color: #FFFFFF !important;
        text-decoration: none !important;
        font-weight: 600;
        font-size: 0.9rem;
        padding: 0.65rem 1.25rem;
        border-radius: 8px;
        box-shadow: 0 2px 6px rgba(0, 94, 164, 0.22);
        transition: transform 120ms ease-out, background-color 120ms ease-out;
      }
      .hero-cta:hover {
        background: #004B84;
        transform: translateY(-1px);
      }
      .guide-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 12px;
      }
      @media (max-width: 768px) {
        .guide-grid { grid-template-columns: 1fr; }
      }
      .guide-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        font-size: 0.85rem;
        color: #475569;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
      }
      section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
      }
      div[data-testid="stTabs"] > div:first-child {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0 12px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
      }
      .guide-card strong {
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: #005EA4;
        font-size: 0.78rem;
        letter-spacing: 0.4px;
        display: block;
        margin-bottom: 4px;
      }
      div[data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
      }
      div[data-testid="stMetricLabel"] {
        font-size: 0.8rem;
        color: #475569;
        font-weight: 600;
      }
      div[data-testid="stMetricValue"] {
        font-size: 1.38rem;
        color: #0F172A;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
      }
      button[data-baseweb="tab"] {
        font-weight: 600;
        font-size: 0.94rem;
        padding: 0.6rem 1.05rem;
      }
      .stAppDeployButton,
      [data-testid="stAppDeployButton"],
      [data-testid="stMainMenu"],
      #MainMenu {
        display: none !important;
      }
      .legend-pill {
        display: inline-flex; align-items: center; gap: 6px;
        padding: 4px 12px; border-radius: 999px; font-size: 0.83rem;
        background: #FFFFFF; color: #0F172A; font-weight: 500;
        border: 1px solid #E2E8F0; margin-right: 8px; margin-bottom: 8px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
      }
      .legend-dot { width: 11px; height: 11px; border-radius: 50%; display: inline-block; }
      div[data-testid="stDownloadButton"] > button {
        background-color: #FFFFFF;
        color: #0F172A;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        font-weight: 500;
        font-size: 0.88rem;
        padding: 0.5rem 0.9rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
        transition: border-color 120ms ease-out, color 120ms ease-out, background-color 120ms ease-out;
      }
      div[data-testid="stDownloadButton"] > button:hover {
        border-color: #005EA4;
        color: #005EA4;
        background-color: #F8FAFC;
      }
    </style>
    """
)


# ---------------------------------------------------------------------------
# Cached data & overlay loaders
# ---------------------------------------------------------------------------
@st.cache_data
def load_boundary_geojson(path_str: str) -> dict:
    with open(path_str, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_localities() -> Dict[str, dict]:
    if not config.LOCALITIES_BOUNDARY_PATH.exists():
        return {}
    gdf = gpd.read_file(config.LOCALITIES_BOUNDARY_PATH).to_crs(config.MAP_CRS)
    localities = {}
    for _, row in gdf.iterrows():
        name = row["name"]
        feat = {
            "type": "Feature",
            "properties": {"name": name},
            "geometry": json.loads(gpd.GeoSeries([row.geometry]).to_json())["features"][0]["geometry"],
        }
        localities[name] = feat
    return localities


@st.cache_data
def load_period_metadata(period_key: str) -> Optional[dict]:
    meta_path = config.get_period_output_dir(period_key) / "metadata.json"
    if not meta_path.exists():
        return None
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_model_metrics() -> Optional[dict]:
    if not config.MODEL_METRICS_PATH.exists():
        return None
    with open(config.MODEL_METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def get_cached_classified_overlay(tif_path_str: str, visible_tuple: tuple):
    return build_classified_overlay(Path(tif_path_str), visible_classes=visible_tuple)


@st.cache_data
def get_cached_satellite_overlay(tif_path_str: str):
    return build_satellite_rgb_overlay(Path(tif_path_str))


def get_available_periods() -> List[str]:
    available = []
    for key in config.OBSERVATION_PERIODS:
        cls_path = config.get_period_output_dir(key) / "classified.tif"
        if cls_path.exists():
            available.append(key)
    return available


def _is_non_trivial_drawing(drawn: dict) -> bool:
    """Return True if a GeoJSON drawing has non-zero area (ignores single-click 0-area shapes)."""
    try:
        geom = drawn.get("geometry") if isinstance(drawn, dict) and drawn.get("type") == "Feature" else drawn
        if not geom:
            return False
        s = shapely_shape(geom)
        return s.is_valid and s.area > 1e-9
    except Exception:
        return False


def init_session_state() -> None:
    defaults = {
        "region_mode": "Entire Jodhpur",
        "pending_region_override": None,
        "pending_custom_geom": None,
        "drawn_geom_signature": None,
        "had_client_drawing": False,
        "analyzed_result": None,
        "analyzed_geom": None,
        "analyzed_region_name": None,
        "analyzed_period": None,
        "comparison_result": None,
        "comparison_new_built_overlay": None,
        "map_reset_counter": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _on_region_dropdown_change() -> None:
    if st.session_state.region_mode != "Custom Area (Draw on Map)":
        st.session_state.pending_custom_geom = None
        st.session_state.drawn_geom_signature = None
        st.session_state.had_client_drawing = False
        st.session_state.map_reset_counter += 1


init_session_state()

# Apply any deferred dropdown switch (e.g. auto-switching to Custom Area when user draws)
if st.session_state.pending_region_override is not None:
    st.session_state.region_mode = st.session_state.pending_region_override
    st.session_state.pending_region_override = None

# ---------------------------------------------------------------------------
# Header (Stitch-inspired welcoming hero + animated 3-step guide)
# ---------------------------------------------------------------------------
st.html(
    """
    <section class="stitch-hero">
      <div class="hero-top-row animate-fade-up" style="justify-content: flex-end;">
        <span class="spec-pill"><span class="spec-dot"></span>Sentinel-2 L2A · Random Forest · 20 m</span>
      </div>
      <div class="hero-main animate-fade-up animate-delay-1">
        <div>
          <h1 class="hero-title">Jodhpur Land Analyzer</h1>
          <div class="hero-subtitle">Interactive Urban Land Cover Analysis &amp; Historical Change Detection</div>
          <div class="hero-desc">Measure built-up growth, vegetation, barren land, and water bodies across Jodhpur city using real Sentinel-2 satellite imagery and Machine Learning.</div>
        </div>
        <a href="#workspace" class="hero-cta">Start Analysing Map ↓</a>
      </div>
      <div class="guide-grid">
        <div class="guide-card animate-fade-up animate-delay-1"><strong>1. WHERE</strong>Select Entire Jodhpur, a locality, or draw a custom polygon on the map.</div>
        <div class="guide-card animate-fade-up animate-delay-2"><strong>2. HOW MUCH</strong>Compute real area in km² and land-cover percentages dynamically.</div>
        <div class="guide-card animate-fade-up animate-delay-3"><strong>3. HOW IT CHANGED</strong>Compare 2020, 2023, and Latest satellite imagery side-by-side.</div>
      </div>
    </section>
    <div id="workspace"></div>
    """
)

available_periods = get_available_periods()
study_geojson = load_boundary_geojson(str(config.JODHPUR_BOUNDARY_PATH))
localities_map = load_localities()

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Analysis Controls")

    if not available_periods:
        st.warning(
            "No classified rasters found yet. Authenticate Google Earth Engine and run "
            "`python run_pipeline.py` to download Sentinel-2 imagery and train the model."
        )
        selected_period = None
    else:
        selected_period = st.selectbox(
            "Observation Period",
            options=available_periods,
            format_func=lambda k: config.OBSERVATION_PERIODS[k]["label"],
        )

    region_options = ["Entire Jodhpur"] + list(localities_map.keys()) + ["Custom Area (Draw on Map)"]
    selected_region_mode = st.selectbox(
        "Region Selection",
        options=region_options,
        key="region_mode",
        on_change=_on_region_dropdown_change,
    )

    st.divider()
    st.subheader("Map Layers & Filters")
    show_satellite = st.checkbox("Show Sentinel-2 Imagery", value=True)
    show_classified = st.checkbox("Show Classification Overlay", value=True)
    overlay_opacity = st.slider("Classification Opacity", 0.0, 1.0, 0.70, 0.05)

    st.markdown("**Land Category Filters** *(visual only)*")
    visible_classes: List[int] = []
    for cid, cname in config.CLASS_NAMES.items():
        if st.checkbox(cname, value=True, key=f"filter_cls_{cid}"):
            visible_classes.append(cid)

    st.divider()
    analyse_label = (
        "Analyse Entire Jodhpur"
        if selected_region_mode == "Entire Jodhpur"
        else "Analyse Selected Area"
    )
    analyse_clicked = st.button(
        analyse_label,
        type="primary",
        use_container_width=True,
        disabled=(selected_period is None),
    )
    clear_clicked = st.button("Clear Selection / Reset Map", use_container_width=True)

if clear_clicked:
    st.session_state.pending_custom_geom = None
    st.session_state.drawn_geom_signature = None
    st.session_state.had_client_drawing = False
    st.session_state.pending_region_override = None
    st.session_state.analyzed_result = None
    st.session_state.analyzed_geom = None
    st.session_state.analyzed_region_name = None
    st.session_state.analyzed_period = None
    st.session_state.comparison_result = None
    st.session_state.comparison_new_built_overlay = None
    st.session_state.map_reset_counter += 1
    st.rerun()

# Determine active pending geometry based on dropdown
if selected_region_mode == "Entire Jodhpur":
    pending_geom = study_geojson["features"][0]
    pending_name = "Entire Jodhpur"
elif selected_region_mode in localities_map:
    pending_geom = localities_map[selected_region_mode]
    pending_name = f"{selected_region_mode} (Approx. Locality)"
else:
    pending_geom = st.session_state.pending_custom_geom
    pending_name = "Custom Drawn Area"

# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------
tab_explore, tab_compare, tab_model, tab_about = st.tabs(
    [
        "Explore & Analyse",
        "Historical Comparison",
        "Model Performance",
        "About & Methodology",
    ]
)

# ===========================================================================
# TAB 1: EXPLORE & ANALYSE
# ===========================================================================
with tab_explore:
    if selected_period is None:
        st.info(
            "### Setup Required\n"
            "Real Sentinel-2 satellite imagery has not been downloaded yet.\n\n"
            "1. Authenticate Google Earth Engine: `earthengine authenticate`\n"
            "2. Set your Google Cloud Project: `export EE_PROJECT=YOUR_PROJECT_ID`\n"
            "3. Run the offline ML pipeline: `python run_pipeline.py`\n"
            "4. Refresh this page."
        )
    else:
        period_dir = config.get_period_output_dir(selected_period)
        cls_tif_path = period_dir / "classified.tif"
        sat_tif_path = period_dir / "satellite.tif"
        period_meta = load_period_metadata(selected_period)

        if period_meta:
            st.info(
                f"**Active Period:** {period_meta.get('label', selected_period)} | "
                f"**Sentinel-2 Scenes:** {period_meta.get('scene_count', '?')} "
                f"({period_meta.get('earliest_scene_date', '?')} to {period_meta.get('latest_scene_date', '?')}) | "
                f"**Resolution:** {period_meta.get('resolution_metres', 20)} m"
            )

        # Render Stitch semantic container legend pills
        pill_styles = {
            0: ("#FFEDEA", "#410002"),
            1: ("#EAF8EC", "#002204"),
            2: ("#FEF8E2", "#261A00"),
            3: ("#EAF1FF", "#001C38"),
        }
        legend_html = "".join(
            f'<span class="legend-pill" style="background:{pill_styles[cid][0]}; color:{pill_styles[cid][1]};">'
            f'<span class="legend-dot" style="background:{config.CLASS_COLORS[cid]};"></span>{cname}</span>'
            for cid, cname in config.CLASS_NAMES.items()
        )
        legend_html += '<span class="legend-pill" style="background:#F1F5F9; color:#475569;"><span class="legend-dot" style="background:#9E9E9E;"></span>Unknown / No-Data</span>'
        st.markdown(legend_html, unsafe_allow_html=True)

        # Build raster overlays (cached)
        cls_overlay = (
            get_cached_classified_overlay(str(cls_tif_path), tuple(visible_classes))
            if show_classified and cls_tif_path.exists()
            else None
        )
        sat_overlay = (
            get_cached_satellite_overlay(str(sat_tif_path))
            if show_satellite and sat_tif_path.exists()
            else None
        )

        fmap = create_jodhpur_map(
            study_boundary_path=config.JODHPUR_BOUNDARY_PATH,
            classified_overlay=cls_overlay,
            satellite_overlay=sat_overlay,
            show_satellite=show_satellite,
            show_classified=show_classified,
            overlay_opacity=overlay_opacity,
            highlight_geojson=pending_geom,
            enable_draw=True,
        )

        map_output = st_folium(
            fmap,
            height=520,
            use_container_width=True,
            key=f"jodhpur_map_{st.session_state.map_reset_counter}",
            returned_objects=["last_active_drawing", "all_drawings"],
        )

        # Capture drawn polygon safely across reruns and replace previous polygon immediately
        if map_output:
            all_drawings = map_output.get("all_drawings") or []
            drawn = map_output.get("last_active_drawing") or (all_drawings[-1] if all_drawings else None)
            if drawn is not None and _is_non_trivial_drawing(drawn):
                sig = json.dumps(drawn, sort_keys=True)
                if sig != st.session_state.drawn_geom_signature:
                    st.session_state.drawn_geom_signature = sig
                    st.session_state.pending_custom_geom = drawn
                    if selected_region_mode != "Custom Area (Draw on Map)":
                        st.session_state.pending_region_override = "Custom Area (Draw on Map)"
                    st.rerun()

        if selected_region_mode == "Custom Area (Draw on Map)" and pending_geom is None:
            st.caption(
                "**How to draw:** Click the **Polygon** icon on the left side of the map, click your corners, "
                "and click **Finish** (or click the starting point) to close the shape. Then click **Analyse Selected Area**."
            )

        # Execute analysis on button click
        if analyse_clicked:
            if pending_geom is None:
                st.error(
                    "No completed polygon detected yet. Click the **Polygon** tool on the map, place your corners, "
                    "and click **Finish** before clicking **Analyse Selected Area**."
                )
            else:
                try:
                    result = analyze_polygon_area(
                        selected_geom_wgs84=pending_geom,
                        classified_raster_path=cls_tif_path,
                        study_boundary_path=config.JODHPUR_BOUNDARY_PATH,
                        region_name=pending_name,
                    )
                    st.session_state.analyzed_result = result
                    st.session_state.analyzed_geom = pending_geom
                    st.session_state.analyzed_region_name = pending_name
                    st.session_state.analyzed_period = selected_period
                except AreaAnalysisError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Unexpected analysis error: {exc}")

        # Display results if available
        res = st.session_state.analyzed_result
        if res is not None:
            # Warn if pending selection differs from last analysed selection
            if (
                st.session_state.analyzed_region_name != pending_name
                or st.session_state.analyzed_period != selected_period
                or (
                    selected_region_mode == "Custom Area (Draw on Map)"
                    and pending_geom != st.session_state.analyzed_geom
                )
            ):
                st.warning(
                    f"Showing results for **{st.session_state.analyzed_region_name}** "
                    f"({st.session_state.analyzed_period}). Click **{analyse_label}** to update for your current selection."
                )

            if res["was_clipped"]:
                st.info("Note: Your selected region extended outside the Jodhpur study boundary and was clipped to it.")

            st.subheader(f"Land-Cover Statistics — {res['region_name']}")
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Total Area", f"{res['total_area_km2']:.3f} km²")
            c2.metric("Valid Classified Area", f"{res['valid_classified_area_km2']:.3f} km²")
            c3.metric("Built-up", f"{res['built_up_percentage']:.1f}%", f"{res['built_up_area_km2']:.3f} km²")
            c4.metric("Non-Built-up", f"{res['non_built_up_percentage']:.1f}%", f"{res['non_built_up_area_km2']:.3f} km²")
            ratio_str = f"{res['built_to_nonbuilt_ratio']:.2f}" if res["built_to_nonbuilt_ratio"] is not None else "N/A"
            c5.metric("Built-up : Non-Built-up", ratio_str)

            st.caption(
                f"Rasterized area: {res['total_area_km2']:.4f} km² ({res['total_pixels']:,} pixels @ {res['pixel_area_m2']:.0f} m²/pixel) | "
                f"Vector polygon area: {res['vector_area_km2']:.4f} km² | Unknown/No-Data: {res['unknown_percentage']:.2f}% · "
                f"*Ratio > 1.0 means more built-up land than combined vegetation, barren, and water.*"
            )

            # Charts
            chart_df = pd.DataFrame(
                [
                    {
                        "Category": cname,
                        "Area (km²)": stats["area_km2"],
                        "Percentage (%)": stats["percentage"],
                        "Color": stats["color"],
                    }
                    for cname, stats in res["categories"].items()
                ]
            )
            if res["unknown_pixels"] > 0:
                chart_df = pd.concat(
                    [
                        chart_df,
                        pd.DataFrame(
                            [
                                {
                                    "Category": "Unknown / No-Data",
                                    "Area (km²)": res["unknown_area_km2"],
                                    "Percentage (%)": res["unknown_percentage"],
                                    "Color": config.CLASS_COLORS[config.NODATA_VALUE],
                                }
                            ]
                        ),
                    ],
                    ignore_index=True,
                )

            col_pie, col_bar = st.columns(2)
            with col_pie:
                fig_pie = px.pie(
                    chart_df,
                    names="Category",
                    values="Area (km²)",
                    hole=0.45,
                    color="Category",
                    color_discrete_map=dict(zip(chart_df["Category"], chart_df["Color"])),
                    title="Land-Cover Distribution",
                )
                fig_pie.update_traces(textposition="inside", textinfo="percent")
                fig_pie.update_layout(margin=dict(l=16, r=16, t=44, b=16))
                st.plotly_chart(fig_pie, use_container_width=True)

            with col_bar:
                fig_bar = px.bar(
                    chart_df,
                    x="Category",
                    y="Area (km²)",
                    color="Category",
                    text="Percentage (%)",
                    color_discrete_map=dict(zip(chart_df["Category"], chart_df["Color"])),
                    title="Area by Land-Cover Category (km²)",
                )
                fig_bar.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig_bar.update_layout(showlegend=False)
                st.plotly_chart(fig_bar, use_container_width=True)

            # Detailed table
            table_rows = [
                {
                    "Category": cname,
                    "Pixels (20 m)": stats["pixels"],
                    "Area (km²)": stats["area_km2"],
                    "Share (%)": stats["percentage"],
                }
                for cname, stats in res["categories"].items()
            ]
            table_rows.append(
                {
                    "Category": "Unknown / No-Data",
                    "Pixels (20 m)": res["unknown_pixels"],
                    "Area (km²)": res["unknown_area_km2"],
                    "Share (%)": res["unknown_percentage"],
                }
            )
            st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

            # Downloads
            st.markdown("#### Export Reports")
            analyzed_cls_path = config.get_period_output_dir(st.session_state.analyzed_period) / "classified.tif"
            analyzed_meta = load_period_metadata(st.session_state.analyzed_period)
            model_metrics = load_model_metrics()

            dl_container = st.container()
            with dl_container:
                dl1, dl2, dl3, dl4 = st.columns(4)
                dl1.download_button(
                    "CSV Statistics",
                    data=build_area_csv_bytes(res, analyzed_meta),
                    file_name=f"jodhpur_{st.session_state.analyzed_period}_stats.csv",
                    mime="text/csv",
                    use_container_width=True,
                    key="dl_area_csv",
                )
                dl2.download_button(
                    "Map Image (PNG)",
                    data=render_selected_map_png_bytes(
                        st.session_state.analyzed_geom,
                        analyzed_cls_path,
                        visible_classes=visible_classes,
                    ),
                    file_name=f"jodhpur_{st.session_state.analyzed_period}_map.png",
                    mime="image/png",
                    use_container_width=True,
                    key="dl_area_png",
                )
                dl3.download_button(
                    "Boundary (GeoJSON)",
                    data=build_region_geojson_bytes(st.session_state.analyzed_geom, res["region_name"]),
                    file_name="selected_region.geojson",
                    mime="application/geo+json",
                    use_container_width=True,
                    key="dl_area_geojson",
                )
                dl4.download_button(
                    "Printable Report (HTML)",
                    data=build_printable_html_report(res, analyzed_meta, model_metrics),
                    file_name=f"jodhpur_{st.session_state.analyzed_period}_report.html",
                    mime="text/html",
                    use_container_width=True,
                    key="dl_area_html",
                )

# ===========================================================================
# TAB 2: HISTORICAL COMPARISON
# ===========================================================================
with tab_compare:
    if len(available_periods) < 2:
        st.info(
            "Historical comparison requires at least two classified observation periods "
            "(e.g., `2020`, `2023`, `latest`). Run `python run_pipeline.py` to generate them."
        )
    else:
        col_y1, col_y2, col_btn = st.columns([2, 2, 1.4])
        with col_y1:
            period_t1 = st.selectbox(
                "Earlier Observation Period",
                options=available_periods,
                index=0,
                format_func=lambda k: config.OBSERVATION_PERIODS[k]["label"],
                key="cmp_t1",
            )
        with col_y2:
            period_t2 = st.selectbox(
                "Later Observation Period",
                options=available_periods,
                index=len(available_periods) - 1,
                format_func=lambda k: config.OBSERVATION_PERIODS[k]["label"],
                key="cmp_t2",
            )
        with col_btn:
            st.write("")
            st.write("")
            compare_clicked = st.button("Compare Years", type="primary", use_container_width=True)

        st.caption(f"Comparing region: **{pending_name}** (change region in the sidebar).")

        if compare_clicked:
            if pending_geom is None:
                st.error("No geographical area selected. Draw a polygon on the Explore tab or choose a region in the sidebar.")
            else:
                try:
                    t1_path = config.get_period_output_dir(period_t1) / "classified.tif"
                    t2_path = config.get_period_output_dir(period_t2) / "classified.tif"
                    cmp_res, new_mask, win_tf, crs_str = compare_periods(
                        selected_geom_wgs84=pending_geom,
                        raster_t1_path=t1_path,
                        raster_t2_path=t2_path,
                        period_t1_label=config.OBSERVATION_PERIODS[period_t1]["label"],
                        period_t2_label=config.OBSERVATION_PERIODS[period_t2]["label"],
                        study_boundary_path=config.JODHPUR_BOUNDARY_PATH,
                        region_name=pending_name,
                    )
                    st.session_state.comparison_result = (cmp_res, period_t1, period_t2, pending_geom)
                    if new_mask is not None and win_tf is not None:
                        st.session_state.comparison_new_built_overlay = build_newly_built_overlay(
                            new_mask, win_tf, crs_str
                        )
                except Exception as exc:
                    st.error(f"Comparison error: {exc}")

        if st.session_state.comparison_result is not None:
            cmp_res, p1, p2, cmp_geom = st.session_state.comparison_result
            if p1 == p2:
                st.info("You selected the same observation period for both years; all changes are 0.")

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric(f"Built-up ({p1})", f"{cmp_res['built_up_t1_pct']:.1f}%", f"{cmp_res['built_up_t1_km2']:.3f} km²")
            m2.metric(f"Built-up ({p2})", f"{cmp_res['built_up_t2_pct']:.1f}%", f"{cmp_res['built_up_t2_km2']:.3f} km²")
            m3.metric(
                "Built-up Change",
                f"{cmp_res['built_up_pct_point_change']:+.2f} pp",
                f"{cmp_res['built_up_change_km2']:+.3f} km²",
            )
            m4.metric("Newly Built-up Pixels", f"{cmp_res['newly_built_up_area_km2']:.3f} km²")
            m5.metric("Common Valid Coverage", f"{cmp_res['common_valid_coverage_pct']:.1f}%")

            st.caption(cmp_res["disclaimer"])

            # Side-by-side maps
            map_col1, map_col2 = st.columns(2)
            with map_col1:
                st.markdown(f"**{cmp_res['period_t1']}**")
                ov1 = get_cached_classified_overlay(
                    str(config.get_period_output_dir(p1) / "classified.tif"),
                    tuple(visible_classes),
                )
                fmap1 = create_jodhpur_map(
                    classified_overlay=ov1,
                    show_satellite=False,
                    show_classified=True,
                    overlay_opacity=overlay_opacity,
                    highlight_geojson=cmp_geom,
                    enable_draw=False,
                )
                st_folium(fmap1, height=360, use_container_width=True, key=f"cmp_map1_{p1}")

            with map_col2:
                st.markdown(f"**{cmp_res['period_t2']}**")
                ov2 = get_cached_classified_overlay(
                    str(config.get_period_output_dir(p2) / "classified.tif"),
                    tuple(visible_classes),
                )
                fmap2 = create_jodhpur_map(
                    classified_overlay=ov2,
                    show_satellite=False,
                    show_classified=True,
                    overlay_opacity=overlay_opacity,
                    highlight_geojson=cmp_geom,
                    enable_draw=False,
                )
                st_folium(fmap2, height=360, use_container_width=True, key=f"cmp_map2_{p2}")

            # Grouped bar chart
            cmp_rows = []
            for cname, stats in cmp_res["categories"].items():
                cmp_rows.append({"Category": cname, "Period": cmp_res["period_t1"], "Area (km²)": stats["t1_area_km2"]})
                cmp_rows.append({"Category": cname, "Period": cmp_res["period_t2"], "Area (km²)": stats["t2_area_km2"]})
            fig_cmp = px.bar(
                pd.DataFrame(cmp_rows),
                x="Category",
                y="Area (km²)",
                color="Period",
                barmode="group",
                title="Land-Cover Comparison Between Selected Periods",
            )
            st.plotly_chart(fig_cmp, use_container_width=True)

            # Optional Newly Built-up Highlight Map
            if st.session_state.comparison_new_built_overlay is not None:
                with st.expander("View Newly Developed Built-up Areas Map (Non-Built-up → Built-up)"):
                    st.caption("Highlighted in bright magenta-red where non-built-up pixels became built-up.")
                    fmap_new = create_jodhpur_map(
                        classified_overlay=st.session_state.comparison_new_built_overlay,
                        show_satellite=False,
                        show_classified=True,
                        overlay_opacity=0.85,
                        highlight_geojson=cmp_geom,
                        enable_draw=False,
                    )
                    st_folium(fmap_new, height=340, use_container_width=True, key="cmp_new_built_map")

            # Change table & CSV download
            delta_table = pd.DataFrame(
                [
                    {
                        "Category": cname,
                        f"{cmp_res['period_t1']} (km²)": s["t1_area_km2"],
                        f"{cmp_res['period_t2']} (km²)": s["t2_area_km2"],
                        "Area Change (km²)": s["area_change_km2"],
                        f"{cmp_res['period_t1']} (%)": s["t1_pct"],
                        f"{cmp_res['period_t2']} (%)": s["t2_pct"],
                        "Change (Percentage Points)": s["pct_point_change"],
                    }
                    for cname, s in cmp_res["categories"].items()
                ]
            )
            st.dataframe(delta_table, use_container_width=True, hide_index=True)

            st.download_button(
                "Export Comparison CSV",
                data=build_comparison_csv_bytes(cmp_res),
                file_name=f"jodhpur_comparison_{p1}_vs_{p2}.csv",
                mime="text/csv",
                key="dl_cmp_csv",
            )

# ===========================================================================
# TAB 3: MODEL PERFORMANCE
# ===========================================================================
with tab_model:
    metrics = load_model_metrics()
    if metrics is None:
        st.info("Model evaluation metrics not found yet. Run `python run_pipeline.py` to train and evaluate the Random Forest model.")
    else:
        st.subheader("Random Forest Classifier — Evaluation Metrics")
        k1, k2, k3 = st.columns(3)
        k1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        k2.metric("Precision (Weighted)", f"{metrics['precision_weighted'] * 100:.2f}%")
        k3.metric("Recall (Weighted)", f"{metrics['recall_weighted'] * 100:.2f}%")
        k4, k5, k6 = st.columns(3)
        k4.metric("F1-Score (Weighted)", f"{metrics['f1_weighted'] * 100:.2f}%")
        k5.metric("Train Samples", f"{metrics['training_samples']:,}")
        k6.metric("Test Samples", f"{metrics['testing_samples']:,}")

        st.info(metrics["reference_label_note"])

        col_cm, col_fi = st.columns(2)
        with col_cm:
            labels = metrics["confusion_matrix_labels"]
            cm_fig = px.imshow(
                metrics["confusion_matrix"],
                x=labels,
                y=labels,
                text_auto=True,
                color_continuous_scale="Blues",
                labels={"x": "Predicted Class", "y": "Reference Class (Dynamic World)", "color": "Pixels"},
                title="Confusion Matrix (Spatial Block Test Set)",
            )
            st.plotly_chart(cm_fig, use_container_width=True)

        with col_fi:
            fi_df = pd.DataFrame(
                [
                    {"Feature": k, "Importance": v}
                    for k, v in metrics["feature_importance"].items()
                ]
            ).sort_values("Importance", ascending=True)
            fi_fig = px.bar(
                fi_df,
                x="Importance",
                y="Feature",
                orientation="h",
                title="Random Forest Feature Importance",
            )
            st.plotly_chart(fi_fig, use_container_width=True)

        st.subheader("Per-Class Performance")
        per_cls_rows = [
            {"Class": cname, **vals}
            for cname, vals in metrics["per_class_metrics"].items()
        ]
        st.dataframe(pd.DataFrame(per_cls_rows), use_container_width=True, hide_index=True)

        with st.expander("How to interpret these metrics (Viva-friendly explanation)"):
            st.markdown(
                """
                - **Random Forest:** An ensemble of 100 decision trees. Each tree votes on whether a 20 m × 20 m pixel is Built-up, Vegetation, Barren land, or Water based on its 9 spectral features (`B2, B3, B4, B8, B11, B12, NDVI, NDBI, NDWI`).
                - **Spatial Block Split (80% / 20%):** Instead of randomly splitting neighbouring pixels, the map is divided into 500 m × 500 m blocks. Entire blocks are held out for testing so the model cannot "memorize" adjacent pixels.
                - **Accuracy:** Percentage of test pixels where our Random Forest agrees with Dynamic World reference labels.
                - **Precision:** When the model predicts a class (e.g., Built-up), how often is it right?
                - **Recall:** Out of all actual pixels of that class, how many did the model successfully find?
                - **F1-Score:** Harmonic mean of Precision and Recall.
                """
            )

# ===========================================================================
# TAB 4: ABOUT & METHODOLOGY
# ===========================================================================
with tab_about:
    st.subheader("Project Overview")
    st.markdown(
        """
        **Jodhpur Land Analyzer** is a B.Tech Information Technology minor project that combines
        **Sentinel-2 multispectral satellite imagery**, **Google Earth Engine**, and a **Scikit-learn
        Random Forest** classifier to interactively measure urban land cover and historical change
        in **Jodhpur city, Rajasthan, India**.
        """
    )

    st.subheader("Methodology & Formulas")
    st.markdown(
        """
        1. **Offline Data & ML Stage (`run_pipeline.py`):**
           - Downloads cloud-masked Sentinel-2 Surface Reflectance (`COPERNICUS/S2_SR_HARMONIZED`) median composites on a uniform **20 m × 20 m** grid in **WGS 84 / UTM Zone 43N (`EPSG:32643`)**.
           - Computes three spectral indices:
             - **NDVI** = `(B8 - B4) / (B8 + B4)` (Vegetation)
             - **NDBI** = `(B11 - B8) / (B11 + B8)` (Built-up)
             - **NDWI** = `(B3 - B8) / (B3 + B8)` (Water)
           - Samples high-confidence (≥ 0.70) labels from **Google Dynamic World (`GOOGLE/DYNAMICWORLD/V1`)** using spatial block splitting and trains a Random Forest classifier.
        2. **Dynamic Geographical Area Calculation:**
           - User-drawn polygons (`EPSG:4326`) are reprojected to `EPSG:32643`, clipped to the Jodhpur study boundary, and masked against the classified GeoTIFF.
           - Each 20 m × 20 m pixel has an exact area of **400 m²** (`0.0004 km²`).
           - `Category Area (km²) = Pixel Count × Pixel Area (m²) / 1,000,000`
        3. **Historical Change Detection:**
           - Uses a **common valid-pixel mask** across both years so cloud-cover differences do not create artificial change.
           - Reports both **area change (km²)** and **percentage-point change (pp)**.
        """
    )

    st.subheader("Study Boundary & Limitations")
    boundary_props = study_geojson["features"][0]["properties"]
    st.json(boundary_props)
    st.markdown(
        """
        - **Approximate Boundaries:** Both `jodhpur.geojson` and `localities.geojson` are documented approximate urban study boundaries, not official municipal ward boundaries.
        - **Arid Region Confusion:** Jodhpur's dry soil, sandstone, and rocky terrain can have spectral signatures similar to concrete/built-up surfaces at 20 m resolution.
        - **Reference Labels:** Dynamic World provides model-generated reference labels, not independently verified field ground truth.
        - **Physical Land Cover Only:** Results estimate physical surface coverage and do not represent land ownership, zoning, or legal construction rights.
        """
    )
