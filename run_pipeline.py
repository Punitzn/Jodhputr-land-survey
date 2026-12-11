"""Offline ML & GIS pipeline for Jodhpur Land Analyzer.

Stage 1 (Data Collection): Downloads cloud-masked Sentinel-2 composites and
    high-confidence Dynamic World reference labels via Google Earth Engine.
Stage 2 (Model Training): Trains a single Random Forest classifier across the
    collected periods using spatial block splitting (80% train / 20% test).
Stage 3 (Classification): Generates classified GeoTIFFs and PNG previews for
    each observation period.

Usage:
    python run_pipeline.py
    python run_pipeline.py --periods 2020 2023 latest
    python run_pipeline.py --skip-download
"""

import argparse
from pathlib import Path
from typing import List, Tuple

import config
from src.classification import classify_raster
from src.data_collection import (
    download_dynamic_world_labels,
    download_sentinel2_composite,
    initialize_ee,
)
from src.train_model import train_and_evaluate


def run_pipeline(
    periods: List[str],
    project_id: str | None = None,
    skip_download: bool = False,
    force_download: bool = False,
) -> None:
    """Execute the end-to-end offline data collection, training, and classification pipeline."""
    if not skip_download:
        print("[1/4] Initializing Google Earth Engine...")
        initialize_ee(project_id=project_id)
    else:
        print("[1/4] Skipping GEE download (--skip-download enabled).")

    period_datasets: List[Tuple[str, Path, Path]] = []

    print(f"[2/4] Preparing Sentinel-2 imagery and Dynamic World labels for: {periods}")
    for period_key in periods:
        out_dir = config.get_period_output_dir(period_key)
        sat_path = out_dir / "satellite.tif"
        meta_path = out_dir / "metadata.json"
        dw_path = config.TRAINING_DIR / f"dw_labels_{period_key}.tif"

        if not skip_download:
            if force_download or not (sat_path.exists() and meta_path.exists()):
                print(f"  -> Downloading Sentinel-2 composite for '{period_key}'...")
                meta = download_sentinel2_composite(
                    period_key=period_key,
                    boundary_path=config.JODHPUR_BOUNDARY_PATH,
                    output_tif_path=sat_path,
                    metadata_path=meta_path,
                )
                print(
                    f"     Downloaded {meta['scene_count']} scenes "
                    f"({meta['earliest_scene_date']} to {meta['latest_scene_date']})."
                )
            else:
                print(f"  -> Using cached Sentinel-2 composite for '{period_key}' ({sat_path}).")

            if force_download or not dw_path.exists():
                print(f"  -> Downloading Dynamic World reference labels for '{period_key}'...")
                download_dynamic_world_labels(
                    period_key=period_key,
                    reference_tif_path=sat_path,
                    output_tif_path=dw_path,
                    boundary_path=config.JODHPUR_BOUNDARY_PATH,
                )
            else:
                print(f"  -> Using cached Dynamic World labels for '{period_key}' ({dw_path}).")
        else:
            if not sat_path.exists() or not dw_path.exists():
                raise FileNotFoundError(
                    f"Missing local files for '{period_key}': expected {sat_path} and {dw_path}."
                )

        period_datasets.append((period_key, sat_path, dw_path))

    print("[3/4] Training Random Forest classifier (spatial block split)...")
    metrics = train_and_evaluate(period_datasets)
    print(
        f"     Training complete! Accuracy (vs Dynamic World): {metrics['accuracy'] * 100:.2f}% | "
        f"Train samples: {metrics['training_samples']:,} | Test samples: {metrics['testing_samples']:,}"
    )

    print("[4/4] Generating classified land-cover GeoTIFFs...")
    for period_key, sat_path, _ in period_datasets:
        out_dir = config.get_period_output_dir(period_key)
        cls_path = out_dir / "classified.tif"
        png_path = out_dir / "preview.png"
        classify_raster(
            satellite_tif_path=sat_path,
            output_classified_path=cls_path,
            model_path=config.MODEL_PATH,
            preview_png_path=png_path,
        )
        print(f"  -> Saved {cls_path}")

    print("\nPipeline finished successfully! Launch the dashboard with:")
    print("    streamlit run app.py")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the offline ML & GIS pipeline for Jodhpur Land Analyzer."
    )
    parser.add_argument(
        "--periods",
        nargs="+",
        default=list(config.OBSERVATION_PERIODS.keys()),
        choices=list(config.OBSERVATION_PERIODS.keys()),
        help="Observation periods to process (default: 2020 2023 latest).",
    )
    parser.add_argument(
        "--project",
        type=str,
        default=None,
        help="Optional Google Cloud Project ID for Earth Engine.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip GEE download and retrain/classify using existing local GeoTIFFs.",
    )
    args = parser.parse_args()
    run_pipeline(periods=args.periods, project_id=args.project, skip_download=args.skip_download)


if __name__ == "__main__":
    main()
