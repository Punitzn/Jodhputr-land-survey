"""Random Forest model training and evaluation using spatial block splitting.

Trains a single Scikit-learn RandomForestClassifier across one or more
observation periods using 9 spectral features (B2, B3, B4, B8, B11, B12,
NDVI, NDBI, NDWI) and high-confidence Dynamic World reference labels.
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import rasterio
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

import config
from src.preprocessing import build_feature_stack


def create_spatial_block_split_mask(
    height: int,
    width: int,
    block_size: int = 25,
    test_fraction: float = 0.20,
    random_state: int = config.RANDOM_STATE,
) -> np.ndarray:
    """Create a boolean mask (True = test, False = train) using spatial blocks.

    Grouping pixels into 25x25 (500m x 500m) blocks prevents adjacent pixels from
    leaking across train and test sets.
    """
    n_rows_blocks = int(np.ceil(height / block_size))
    n_cols_blocks = int(np.ceil(width / block_size))
    total_blocks = n_rows_blocks * n_cols_blocks

    rng = np.random.default_rng(random_state)
    block_ids = np.arange(total_blocks)
    n_test_blocks = max(1, int(round(total_blocks * test_fraction)))
    test_blocks = set(rng.choice(block_ids, size=n_test_blocks, replace=False).tolist())

    row_blocks = np.arange(height) // block_size
    col_blocks = np.arange(width) // block_size
    grid_block_ids = row_blocks[:, None] * n_cols_blocks + col_blocks[None, :]

    is_test = np.isin(grid_block_ids, list(test_blocks))
    return is_test


def sample_stratified_pixels(
    features: np.ndarray,
    labels: np.ndarray,
    valid_mask: np.ndarray,
    split_mask: np.ndarray,
    max_per_class: int,
    random_state: int = config.RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample up to max_per_class pixels per valid land-cover class from a given split."""
    rng = np.random.default_rng(random_state)
    x_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []

    for class_id in sorted(config.CLASS_NAMES.keys()):
        class_mask = valid_mask & split_mask & (labels == class_id)
        rows, cols = np.where(class_mask)
        if len(rows) == 0:
            continue

        n_take = min(len(rows), max_per_class)
        chosen_idx = rng.choice(len(rows), size=n_take, replace=False)
        x_parts.append(features[rows[chosen_idx], cols[chosen_idx], :])
        y_parts.append(np.full(n_take, class_id, dtype=np.int32))

    if not x_parts:
        return np.empty((0, len(config.FEATURE_NAMES)), dtype=np.float32), np.empty((0,), dtype=np.int32)

    return np.vstack(x_parts), np.concatenate(y_parts)


def prepare_training_data(
    period_datasets: List[Tuple[str, Path, Path]],
    samples_per_class_per_period: int = config.SAMPLES_PER_CLASS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract spatially separated train (80%) and test (20%) samples across periods.

    Args:
        period_datasets: list of (period_key, satellite_tif_path, dw_labels_tif_path).
        samples_per_class_per_period: target samples per class per period.
    """
    x_train_all, y_train_all = [], []
    x_test_all, y_test_all = [], []

    train_cap = max(1, int(round(samples_per_class_per_period * 0.8)))
    test_cap = max(1, int(round(samples_per_class_per_period * 0.2)))

    for idx, (period_key, sat_path, dw_path) in enumerate(period_datasets):
        features, feat_valid, _ = build_feature_stack(sat_path)
        with rasterio.open(dw_path) as dw_src:
            labels = dw_src.read(1)

        if labels.shape != features.shape[:2]:
            raise ValueError(
                f"Shape mismatch for period '{period_key}': "
                f"features {features.shape[:2]} vs labels {labels.shape}"
            )

        valid_label_mask = np.isin(labels, list(config.CLASS_NAMES.keys()))
        valid_mask = feat_valid & valid_label_mask

        is_test = create_spatial_block_split_mask(
            height=labels.shape[0],
            width=labels.shape[1],
            random_state=config.RANDOM_STATE,
        )
        is_train = ~is_test

        x_tr, y_tr = sample_stratified_pixels(
            features, labels, valid_mask, is_train, train_cap, random_state=config.RANDOM_STATE + idx
        )
        x_te, y_te = sample_stratified_pixels(
            features, labels, valid_mask, is_test, test_cap, random_state=config.RANDOM_STATE + 100 + idx
        )

        if len(y_tr) > 0:
            x_train_all.append(x_tr)
            y_train_all.append(y_tr)
        if len(y_te) > 0:
            x_test_all.append(x_te)
            y_test_all.append(y_te)

    if not x_train_all or not x_test_all:
        raise RuntimeError("Insufficient valid training/testing pixels across provided periods.")

    return (
        np.vstack(x_train_all),
        np.concatenate(y_train_all),
        np.vstack(x_test_all),
        np.concatenate(y_test_all),
    )


def train_and_evaluate(
    period_datasets: List[Tuple[str, Path, Path]],
    model_path: Path = config.MODEL_PATH,
    metrics_path: Path = config.MODEL_METRICS_PATH,
) -> Dict:
    """Train the Random Forest model on spatial blocks, evaluate, and save artifacts."""
    x_train, y_train, x_test, y_test = prepare_training_data(period_datasets)

    clf = RandomForestClassifier(**config.RF_PARAMS)
    clf.fit(x_train, y_train)

    y_pred = clf.predict(x_test)

    class_ids = sorted(config.CLASS_NAMES.keys())
    class_labels = [config.CLASS_NAMES[cid] for cid in class_ids]

    accuracy = float(accuracy_score(y_test, y_pred))
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(
        y_test, y_pred, labels=class_ids, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_test, y_pred, labels=class_ids).tolist()
    report_dict = classification_report(
        y_test, y_pred, labels=class_ids, target_names=class_labels, output_dict=True, zero_division=0
    )

    feature_importance = {
        name: round(float(imp), 6)
        for name, imp in zip(config.FEATURE_NAMES, clf.feature_importances_)
    }

    train_counts = {
        config.CLASS_NAMES[cid]: int(np.sum(y_train == cid)) for cid in class_ids
    }
    test_counts = {
        config.CLASS_NAMES[cid]: int(np.sum(y_test == cid)) for cid in class_ids
    }

    metrics = {
        "model_type": "RandomForestClassifier",
        "hyperparameters": config.RF_PARAMS,
        "feature_names": config.FEATURE_NAMES,
        "class_names": {str(k): v for k, v in config.CLASS_NAMES.items()},
        "training_periods": [p[0] for p in period_datasets],
        "split_strategy": "Spatial block split (25x25 pixel / 500m x 500m blocks, ~80% train / ~20% test)",
        "training_samples": int(len(y_train)),
        "testing_samples": int(len(y_test)),
        "train_class_distribution": train_counts,
        "test_class_distribution": test_counts,
        "accuracy": round(accuracy, 4),
        "precision_weighted": round(float(precision_w), 4),
        "recall_weighted": round(float(recall_w), 4),
        "f1_weighted": round(float(f1_w), 4),
        "per_class_metrics": {
            label: {
                "precision": round(float(report_dict[label]["precision"]), 4),
                "recall": round(float(report_dict[label]["recall"]), 4),
                "f1_score": round(float(report_dict[label]["f1-score"]), 4),
                "support": int(report_dict[label]["support"]),
            }
            for label in class_labels
            if label in report_dict
        },
        "confusion_matrix": cm,
        "confusion_matrix_labels": class_labels,
        "feature_importance": feature_importance,
        "reference_label_note": (
            "Evaluated against Google Dynamic World (GOOGLE/DYNAMICWORLD/V1) reference labels "
            f"(aggregated class confidence >= {config.DW_CONFIDENCE_THRESHOLD:.2f}). "
            "These are model-generated reference labels, not independently verified field ground truth."
        ),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": clf,
            "feature_names": config.FEATURE_NAMES,
            "class_names": config.CLASS_NAMES,
        },
        model_path,
        compress=3,
    )

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics
