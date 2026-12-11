"""Personalized report generation (CSV, PNG map, GeoJSON, and printable HTML)."""

import io
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, Optional, Union

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
from shapely.geometry.base import BaseGeometry

import config
from src.area_analysis import prepare_clipped_geometry


def build_area_csv_bytes(analysis_result: Dict, metadata: Optional[Dict] = None) -> bytes:
    """Create a CSV download containing the selected region's land-cover statistics."""
    rows = []
    for cname, stats in analysis_result["categories"].items():
        rows.append(
            {
                "Region": analysis_result["region_name"],
                "Observation Period": metadata.get("label", "") if metadata else "",
                "Earliest Scene Date": metadata.get("earliest_scene_date", "") if metadata else "",
                "Latest Scene Date": metadata.get("latest_scene_date", "") if metadata else "",
                "Category": cname,
                "Pixels": stats["pixels"],
                "Area (km2)": stats["area_km2"],
                "Percentage (%)": stats["percentage"],
            }
        )

    rows.append(
        {
            "Region": analysis_result["region_name"],
            "Observation Period": metadata.get("label", "") if metadata else "",
            "Earliest Scene Date": metadata.get("earliest_scene_date", "") if metadata else "",
            "Latest Scene Date": metadata.get("latest_scene_date", "") if metadata else "",
            "Category": "Unknown / No-Data",
            "Pixels": analysis_result["unknown_pixels"],
            "Area (km2)": analysis_result["unknown_area_km2"],
            "Percentage (%)": analysis_result["unknown_percentage"],
        }
    )
    rows.append(
        {
            "Region": analysis_result["region_name"],
            "Observation Period": metadata.get("label", "") if metadata else "",
            "Earliest Scene Date": metadata.get("earliest_scene_date", "") if metadata else "",
            "Latest Scene Date": metadata.get("latest_scene_date", "") if metadata else "",
            "Category": "TOTAL SELECTED",
            "Pixels": analysis_result["total_pixels"],
            "Area (km2)": analysis_result["total_area_km2"],
            "Percentage (%)": 100.0,
        }
    )

    df = pd.DataFrame(rows)
    return df.to_csv(index=False).encode("utf-8")


def build_comparison_csv_bytes(comparison_result: Dict) -> bytes:
    """Create a CSV download for historical land-cover change comparison."""
    rows = []
    for cname, stats in comparison_result["categories"].items():
        rows.append(
            {
                "Region": comparison_result["region_name"],
                "Earlier Period": comparison_result["period_t1"],
                "Later Period": comparison_result["period_t2"],
                "Category": cname,
                "Earlier Area (km2)": stats["t1_area_km2"],
                "Later Area (km2)": stats["t2_area_km2"],
                "Area Change (km2)": stats["area_change_km2"],
                "Earlier Share (%)": stats["t1_pct"],
                "Later Share (%)": stats["t2_pct"],
                "Change (Percentage Points)": stats["pct_point_change"],
            }
        )
    df = pd.DataFrame(rows)
    return df.to_csv(index=False).encode("utf-8")


def build_region_geojson_bytes(geom_wgs84: Union[dict, BaseGeometry], region_name: str) -> bytes:
    """Export the selected region geometry as a downloadable GeoJSON file."""
    if isinstance(geom_wgs84, BaseGeometry):
        geom_dict = json.loads(json.dumps(geom_wgs84.__geo_interface__))
    elif isinstance(geom_wgs84, dict) and geom_wgs84.get("type") == "Feature":
        geom_dict = geom_wgs84["geometry"]
    elif isinstance(geom_wgs84, dict) and geom_wgs84.get("type") == "FeatureCollection":
        geom_dict = geom_wgs84["features"][0]["geometry"]
    else:
        geom_dict = geom_wgs84

    feature_collection = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "region_name": region_name,
                    "exported_at": datetime.now().isoformat(timespec="seconds"),
                },
                "geometry": geom_dict,
            }
        ],
    }
    return json.dumps(feature_collection, indent=2).encode("utf-8")


def render_selected_map_png_bytes(
    selected_geom_wgs84: Union[dict, BaseGeometry],
    classified_raster_path: Path,
    visible_classes: Optional[Iterable[int]] = None,
    study_boundary_path: Path = config.JODHPUR_BOUNDARY_PATH,
    max_dim: int = 800,
) -> bytes:
    """Render a crisp PNG image of the classified pixels inside the selected region."""
    visible_set = set(config.CLASS_NAMES.keys()) if visible_classes is None else set(visible_classes)

    with rasterio.open(classified_raster_path) as src:
        clipped_geom, _, _ = prepare_clipped_geometry(
            selected_geom_wgs84, src.crs, study_boundary_path
        )
        minx, miny, maxx, maxy = clipped_geom.bounds
        window = from_bounds(minx, miny, maxx, maxy, transform=src.transform)
        window = window.round_offsets().round_lengths()

        col_off = max(0, int(window.col_off))
        row_off = max(0, int(window.row_off))
        width = min(src.width - col_off, int(window.width) + 1)
        height = min(src.height - row_off, int(window.height) + 1)
        read_win = rasterio.windows.Window(col_off, row_off, width, height)
        band = src.read(1, window=read_win)
        win_transform = src.window_transform(read_win)

    inside_mask = geometry_mask(
        [clipped_geom],
        out_shape=band.shape,
        transform=win_transform,
        invert=True,
    )

    rgba = np.full((band.shape[0], band.shape[1], 4), (245, 247, 250, 255), dtype=np.uint8)
    # Unknown inside polygon -> gray
    rgba[inside_mask] = (180, 180, 180, 255)
    for cid in visible_set:
        if cid in config.CLASS_RGBA:
            r, g, b, _ = config.CLASS_RGBA[cid]
            rgba[inside_mask & (band == cid)] = (r, g, b, 255)

    img = Image.fromarray(rgba, mode="RGBA")
    # Upscale small regions cleanly using nearest-neighbor so pixels stay sharp
    scale_factor = min(max_dim / max(img.width, 1), max_dim / max(img.height, 1))
    if scale_factor > 1.0:
        new_size = (max(1, int(img.width * scale_factor)), max(1, int(img.height * scale_factor)))
        img = img.resize(new_size, resample=Image.NEAREST)

    # Add a compact legend strip at the bottom
    legend_h = 44
    canvas = Image.new("RGBA", (max(img.width, 460), img.height + legend_h), (255, 255, 255, 255))
    canvas.paste(img, (0, 0))
    draw = ImageDraw.Draw(canvas)
    x_cursor = 12
    y_box = img.height + 12
    for cid, cname in config.CLASS_NAMES.items():
        if cid not in visible_set:
            continue
        r, g, b, _ = config.CLASS_RGBA[cid]
        draw.rectangle([x_cursor, y_box, x_cursor + 16, y_box + 16], fill=(r, g, b, 255))
        draw.text((x_cursor + 22, y_box + 2), cname, fill=(30, 41, 59, 255))
        x_cursor += 108

    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    return buf.getvalue()


def build_printable_html_report(
    analysis_result: Dict,
    metadata: Optional[Dict] = None,
    model_metrics: Optional[Dict] = None,
) -> bytes:
    """Generate a self-contained printable HTML report with actual analysis results."""
    obs_label = metadata.get("label", "N/A") if metadata else "N/A"
    date_span = (
        f"{metadata.get('earliest_scene_date', '?')} to {metadata.get('latest_scene_date', '?')}"
        if metadata
        else "N/A"
    )
    acc_str = f"{model_metrics['accuracy'] * 100:.2f}%" if model_metrics else "N/A"

    rows_html = ""
    for cname, stats in analysis_result["categories"].items():
        rows_html += (
            f"<tr><td>{cname}</td><td>{stats['pixels']:,}</td>"
            f"<td>{stats['area_km2']:.4f}</td><td>{stats['percentage']:.2f}%</td></tr>\n"
        )
    rows_html += (
        f"<tr><td>Unknown / No-Data</td><td>{analysis_result['unknown_pixels']:,}</td>"
        f"<td>{analysis_result['unknown_area_km2']:.4f}</td>"
        f"<td>{analysis_result['unknown_percentage']:.2f}%</td></tr>\n"
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Jodhpur Land Analyzer — Report</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 32px; color: #1e293b; }}
    h1 {{ margin-bottom: 4px; }}
    .sub {{ color: #475569; margin-bottom: 24px; }}
    table {{ border-collapse: collapse; width: 100%; margin: 16px 0; }}
    th, td {{ border: 1px solid #cbd5e1; padding: 8px 12px; text-align: left; }}
    th {{ background-color: #f1f5f9; }}
    .note {{ font-size: 0.9em; color: #475569; background: #f8fafc; padding: 12px; border-left: 4px solid #3b82f6; }}
  </style>
</head>
<body>
  <h1>Jodhpur Land Analyzer — Land Cover Report</h1>
  <div class="sub">Interactive Machine Learning-Based Urban Land Analysis</div>
  <p><strong>Selected Region:</strong> {analysis_result['region_name']}</p>
  <p><strong>Observation Period:</strong> {obs_label} (Scenes: {date_span})</p>
  <p><strong>Total Selected Rasterized Area:</strong> {analysis_result['total_area_km2']:.4f} km²
     (Vector area: {analysis_result['vector_area_km2']:.4f} km²)</p>
  <p><strong>Built-up Share:</strong> {analysis_result['built_up_percentage']:.2f}% |
     <strong>Non-Built-up Share:</strong> {analysis_result['non_built_up_percentage']:.2f}%</p>

  <h2>Land Cover Breakdown</h2>
  <table>
    <thead>
      <tr><th>Category</th><th>Pixels (20 m)</th><th>Area (km²)</th><th>Share (%)</th></tr>
    </thead>
    <tbody>
      {rows_html}
    </tbody>
  </table>

  <h2>Model &amp; Limitations</h2>
  <div class="note">
    <p><strong>Classifier:</strong> Scikit-learn Random Forest (9 spectral features: B2, B3, B4, B8, B11, B12, NDVI, NDBI, NDWI).
       Reference agreement accuracy against Google Dynamic World: {acc_str}.</p>
    <p><strong>Limitations:</strong> Estimates physical land cover at 20 m resolution; arid dry soil/rocky terrain in Jodhpur can
       occasionally resemble built-up surfaces. Results do not represent land ownership or legal zoning.</p>
  </div>
</body>
</html>
"""
    return html.encode("utf-8")
