"""Regression tests for GeoJSON boundary loading and serialization."""

import json

import geopandas as gpd

import config
from src.map_utils import create_jodhpur_map


def test_jodhpur_boundary_loads_and_serializes_cleanly():
    with open(config.JODHPUR_BOUNDARY_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["type"] == "FeatureCollection"
    assert len(data["features"]) == 1
    assert data["features"][0]["geometry"]["type"] == "Polygon"


def test_localities_boundary_loads_and_serializes_cleanly():
    gdf = gpd.read_file(config.LOCALITIES_BOUNDARY_PATH).to_crs(config.MAP_CRS)
    assert len(gdf) >= 5
    for _, row in gdf.iterrows():
        serialized = json.loads(gpd.GeoSeries([row.geometry]).to_json())
        assert serialized["features"][0]["geometry"]["type"] in ("Polygon", "MultiPolygon")


def test_create_jodhpur_map_handles_boundary_without_timestamp_error():
    fmap = create_jodhpur_map(
        study_boundary_path=config.JODHPUR_BOUNDARY_PATH,
        show_satellite=False,
        show_classified=False,
        enable_draw=True,
    )
    html = fmap.get_root().render()
    assert "Jodhpur Study Boundary" in html
