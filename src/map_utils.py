"""Folium map construction and georeferenced raster overlay utilities.

Reprojects classified and RGB Sentinel-2 rasters from UTM Zone 43N (EPSG:32643)
to WGS 84 (EPSG:4326) using nearest-neighbor / bilinear resampling so Folium
ImageOverlay aligns accurately with drawn polygons and locality boundaries.
"""

import base64
import io
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import folium
from folium.plugins import Draw
import geopandas as gpd
import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject

import config


def _array_to_data_uri(rgba_img: np.ndarray) -> str:
    """Encode an (H, W, 4) uint8 RGBA array as a base64 PNG data URI."""
    buf = io.BytesIO()
    Image.fromarray(rgba_img, mode="RGBA").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_classified_overlay(
    classified_tif_path: Path,
    visible_classes: Optional[Iterable[int]] = None,
) -> Tuple[str, List[List[float]]]:
    """Reproject a classified GeoTIFF to EPSG:4326 and render an RGBA data URI.

    Returns:
        (data_uri, [[south, west], [north, east]]) for folium.raster_layers.ImageOverlay.
    """
    if visible_classes is None:
        visible_set = set(config.CLASS_NAMES.keys())
    else:
        visible_set = set(visible_classes)

    with rasterio.open(classified_tif_path) as src:
        dst_crs = config.MAP_CRS
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds
        )
        dst_arr = np.full((height, width), config.NODATA_VALUE, dtype=np.uint8)
        reproject(
            source=rasterio.band(src, 1),
            destination=dst_arr,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=config.NODATA_VALUE,
            dst_transform=transform,
            dst_crs=dst_crs,
            dst_nodata=config.NODATA_VALUE,
            resampling=Resampling.nearest,
        )
        west = transform.c
        north = transform.f
        east = west + width * transform.a
        south = north + height * transform.e

    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    for cid in visible_set:
        if cid in config.CLASS_RGBA:
            rgba[dst_arr == cid] = config.CLASS_RGBA[cid]

    return _array_to_data_uri(rgba), [[south, west], [north, east]]


def build_satellite_rgb_overlay(satellite_tif_path: Path) -> Tuple[str, List[List[float]]]:
    """Reproject Sentinel-2 B4/B3/B2 bands to EPSG:4326 and render a true-color PNG data URI."""
    with rasterio.open(satellite_tif_path) as src:
        dst_crs = config.MAP_CRS
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds
        )
        # Sentinel-2 bands in our GeoTIFF: 1=B2, 2=B3, 3=B4
        rgb_reproj = np.zeros((3, height, width), dtype=np.float32)
        for out_idx, band_idx in enumerate([3, 2, 1]):  # R=B4, G=B3, B=B2
            reproject(
                source=rasterio.band(src, band_idx),
                destination=rgb_reproj[out_idx],
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=0,
                dst_transform=transform,
                dst_crs=dst_crs,
                dst_nodata=0,
                resampling=Resampling.bilinear,
            )
        west = transform.c
        north = transform.f
        east = west + width * transform.a
        south = north + height * transform.e

    # Stretch reflectance (typically 0 - 3500 in arid Jodhpur) to 0-255
    valid = np.any(rgb_reproj > 0, axis=0)
    rgb_scaled = np.clip((rgb_reproj / 3500.0) * 255.0, 0, 255).astype(np.uint8)
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    rgba[:, :, 0] = rgb_scaled[0]
    rgba[:, :, 1] = rgb_scaled[1]
    rgba[:, :, 2] = rgb_scaled[2]
    rgba[:, :, 3] = np.where(valid, 255, 0).astype(np.uint8)

    return _array_to_data_uri(rgba), [[south, west], [north, east]]


def build_newly_built_overlay(
    new_built_mask: np.ndarray,
    win_transform: rasterio.Affine,
    src_crs: str,
) -> Tuple[str, List[List[float]]]:
    """Reproject the newly built-up mask (1=new built-up) to EPSG:4326 for Folium."""
    height, width = new_built_mask.shape
    west_src = win_transform.c
    north_src = win_transform.f
    east_src = west_src + width * win_transform.a
    south_src = north_src + height * win_transform.e

    dst_transform, dst_w, dst_h = calculate_default_transform(
        src_crs, config.MAP_CRS, width, height, west_src, south_src, east_src, north_src
    )
    dst_arr = np.full((dst_h, dst_w), config.NODATA_VALUE, dtype=np.uint8)
    reproject(
        source=new_built_mask,
        destination=dst_arr,
        src_transform=win_transform,
        src_crs=src_crs,
        src_nodata=config.NODATA_VALUE,
        dst_transform=dst_transform,
        dst_crs=config.MAP_CRS,
        dst_nodata=config.NODATA_VALUE,
        resampling=Resampling.nearest,
    )

    west = dst_transform.c
    north = dst_transform.f
    east = west + dst_w * dst_transform.a
    south = north + dst_h * dst_transform.e

    rgba = np.zeros((dst_h, dst_w, 4), dtype=np.uint8)
    # Highlight newly built-up pixels in bright magenta-red
    rgba[dst_arr == 1] = (255, 23, 68, 230)
    return _array_to_data_uri(rgba), [[south, west], [north, east]]


def create_jodhpur_map(
    study_boundary_path: Path = config.JODHPUR_BOUNDARY_PATH,
    classified_overlay: Optional[Tuple[str, List[List[float]]]] = None,
    satellite_overlay: Optional[Tuple[str, List[List[float]]]] = None,
    show_satellite: bool = True,
    show_classified: bool = True,
    overlay_opacity: float = 0.70,
    highlight_geojson: Optional[dict] = None,
    enable_draw: bool = True,
    center: Tuple[float, float] = (config.JODHPUR_CENTER_LAT, config.JODHPUR_CENTER_LON),
    zoom_start: int = config.DEFAULT_MAP_ZOOM,
) -> folium.Map:
    """Create the interactive Folium map centered on Jodhpur."""
    m = folium.Map(
        location=[center[0], center[1]],
        zoom_start=zoom_start,
        tiles="OpenStreetMap",
        control_scale=True,
        scroll_wheel_zoom=False,
        touch_zoom=True,
    )

    # Allow trackpad pinch-to-zoom (ctrlKey wheel) while keeping normal scrolling as page scroll
    pinch_js = folium.Element(
        f"""
        <script>
        (function() {{
            var mapObj = {m.get_name()};
            var container = mapObj.getContainer();
            var lastZoomTs = 0;
            container.addEventListener('wheel', function(e) {{
                if (e.ctrlKey) {{
                    e.preventDefault();
                    var now = Date.now();
                    if (now - lastZoomTs > 120) {{
                        lastZoomTs = now;
                        if (e.deltaY < 0) {{
                            mapObj.zoomIn(0.5);
                        }} else if (e.deltaY > 0) {{
                            mapObj.zoomOut(0.5);
                        }}
                    }}
                }}
            }}, {{ passive: false }});

            // Clear any previous drawn shapes the moment a new drawing starts
            mapObj.on('draw:drawstart', function() {{
                mapObj.eachLayer(function(layer) {{
                    if ((layer instanceof L.FeatureGroup) && !(layer instanceof L.GeoJSON)) {{
                        layer.clearLayers();
                    }}
                }});
            }});
        }})();
        </script>
        """
    )
    m.get_root().html.add_child(pinch_js)

    # Optional Esri World Imagery basemap (with attribution; app still works if offline)
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Tiles &copy; Esri &mdash; Source: Esri, Maxar, Earthstar Geographics",
        name="Esri Satellite Basemap",
        overlay=False,
        control=True,
        show=False,
    ).add_to(m)

    if show_satellite and satellite_overlay is not None:
        sat_uri, sat_bounds = satellite_overlay
        folium.raster_layers.ImageOverlay(
            name="Sentinel-2 True Color (Local)",
            image=sat_uri,
            bounds=sat_bounds,
            opacity=1.0,
            interactive=False,
            zindex=1,
        ).add_to(m)

    if show_classified and classified_overlay is not None:
        cls_uri, cls_bounds = classified_overlay
        folium.raster_layers.ImageOverlay(
            name="ML Land-Cover Classification",
            image=cls_uri,
            bounds=cls_bounds,
            opacity=overlay_opacity,
            interactive=False,
            zindex=2,
        ).add_to(m)

    if study_boundary_path.exists():
        study_gdf = gpd.read_file(study_boundary_path).to_crs(config.MAP_CRS)[["geometry"]]
        folium.GeoJson(
            study_gdf.__geo_interface__,
            name="Jodhpur Study Boundary",
            style_function=lambda _: {
                "color": "#1E293B",
                "weight": 2.5,
                "fillOpacity": 0.0,
                "dashArray": "6 4",
            },
        ).add_to(m)

    if highlight_geojson is not None:
        folium.GeoJson(
            highlight_geojson,
            name="Selected Analysis Region",
            style_function=lambda _: {
                "color": "#FF6F00",
                "weight": 3,
                "fillColor": "#FF6F00",
                "fillOpacity": 0.12,
            },
        ).add_to(m)

    if enable_draw:
        Draw(
            export=False,
            position="topleft",
            draw_options={
                "polyline": False,
                "circle": False,
                "circlemarker": False,
                "marker": False,
                "polygon": {
                    "allowIntersection": False,
                    "showArea": False,
                    "shapeOptions": {"color": "#FF6F00", "fillColor": "#FF6F00", "weight": 3, "fillOpacity": 0.15},
                },
                "rectangle": False,
            },
            edit_options={"edit": False, "remove": False},
        ).add_to(m)

    folium.LayerControl(collapsed=True).add_to(m)
    return m
