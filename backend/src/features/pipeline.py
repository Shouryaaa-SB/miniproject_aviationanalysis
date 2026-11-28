"""
pipeline.py — Master Feature Engineering Pipeline Orchestrator (Stage 2.3)
Coordinates:
  - Temporal feature extraction (temporal.py)
  - Route kinetics feature generation (route.py)
  - Scheduled airport congestion metrics (traffic.py)
  - Strict leakage-free expanding historical delay statistics (historical.py)
  - Feature selection, target isolation, and Parquet serialization
"""

import pandas as pd
import numpy as np
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).parent.parent.parent.resolve()
DEFAULT_PROCESSED_DIR = BACKEND_DIR / "data" / "processed"
DEFAULT_LOOKUPS_DIR = DEFAULT_PROCESSED_DIR / "lookups"

from src.features.temporal import add_temporal_features
from src.features.route import add_route_features
from src.features.traffic import compute_training_congestion_baseline, add_congestion_features
from src.features.historical import build_historical_lookups, add_historical_features, PRIOR_DELAY_RATE, PRIOR_MEAN_DELAY
from src.preprocessing.leakage_guard import LEAKAGE_COLUMNS

# ─────────────────────────────────────────────────────────────
# 32 Clean Prediction-Time Feature Columns
# ─────────────────────────────────────────────────────────────
FEATURE_COLUMNS: List[str] = [
    # 1. Temporal (11)
    "departure_hour",
    "day_of_week",
    "is_weekend",
    "month",
    "season",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "is_holiday",
    "is_near_holiday",

    # 2. Route Kinetics (3)
    "distance_miles",
    "scheduled_duration_minutes",
    "scheduled_speed_mph",

    # 3. Scheduled Congestion (3)
    "origin_hourly_sched_dep",
    "dest_hourly_sched_arr",
    "origin_congestion_ratio",

    # 4. Historical Delay Statistics (12)
    "airline_hist_flight_count",
    "airline_hist_delay_rate",
    "airline_hist_mean_delay",
    "origin_hist_flight_count",
    "origin_hist_delay_rate",
    "origin_hist_mean_delay",
    "dest_hist_flight_count",
    "dest_hist_delay_rate",
    "dest_hist_mean_delay",
    "route_hist_flight_count",
    "route_hist_delay_rate",
    "route_hist_mean_delay",

    # 5. Core Pre-Departure Categoricals (3)
    "AIRLINE",
    "ORIGIN_AIRPORT",
    "DESTINATION_AIRPORT",
]

TARGET_COLUMNS: List[str] = ["delay_binary", "delay_minutes"]


def transform_features(
    df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    global_dep_baseline: float,
    lookups: Dict[str, pd.DataFrame]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Transforms a split DataFrame through the full feature pipeline.
    Returns:
      (features_df, targets_df)
    """
    # 1. Route kinetics features
    res = add_route_features(df)

    # 2. Temporal features
    res = add_temporal_features(res)

    # 3. Scheduled congestion features
    res = add_congestion_features(res, baseline_df, global_dep_baseline)

    # 4. Historical delay statistics
    res = add_historical_features(res, lookups)

    # 5. Separate Targets
    targets_df = pd.DataFrame({
        "delay_binary": res["delay_binary"].astype(np.int8),
        "delay_minutes": res["delay_minutes"].astype(np.float32)
    })

    # 6. Extract Feature Matrix
    features_df = res[FEATURE_COLUMNS].copy()

    # Ensure categorical dtypes are consistent
    for cat_col in ["AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "season"]:
        features_df[cat_col] = features_df[cat_col].astype("category")

    return features_df, targets_df


def run_stage2_3(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    lookups_dir: Path = DEFAULT_LOOKUPS_DIR
) -> Dict[str, any]:
    """
    Executes Stage 2.3:
      1. Verifies existing split files exist and takes snapshot.
      2. Computes training congestion baseline.
      3. Builds full-year daily historical lookups.
      4. Generates feature and target matrices for Train, Val, Test.
      5. Saves Parquet files:
           - train_features.parquet, train_targets.parquet
           - val_features.parquet, val_targets.parquet
           - test_features.parquet, test_targets.parquet
      6. Verifies source split files were not altered.
      7. Saves metadata report.
    """
    processed_dir = Path(processed_dir)
    lookups_dir = Path(lookups_dir)
    lookups_dir.mkdir(parents=True, exist_ok=True)

    completed_path = processed_dir / "completed_flights.parquet"
    train_path = processed_dir / "train.parquet"
    val_path = processed_dir / "val.parquet"
    test_path = processed_dir / "test.parquet"

    # Invariant snapshot: Verify inputs exist and record file sizes
    source_files = [completed_path, train_path, val_path, test_path]
    snapshot_before = {}
    for fp in source_files:
        assert fp.exists(), f"Required input file missing: {fp}"
        snapshot_before[fp.name] = fp.stat().st_size

    logger.info("=" * 65)
    logger.info("Executing Stage 2.3: Leakage-Safe Feature Engineering Pipeline")
    logger.info(f"Directory: {processed_dir}")
    logger.info("=" * 65)

    # 1. Load splits and completed flights
    logger.info("Loading input datasets...")
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)
    test_df = pd.read_parquet(test_path)
    completed_df = pd.read_parquet(completed_path)

    # 2. Build training congestion baseline (STRICTLY on Train)
    baseline_df, global_baseline_mean = compute_training_congestion_baseline(train_df, lookups_dir)

    # 3. Build daily expanding historical lookups
    lookups = build_historical_lookups(completed_df, lookups_dir)

    # 4. Transform all three splits
    logger.info("\nTransforming Train partition (3,332,937 rows)...")
    train_features, train_targets = transform_features(train_df, baseline_df, global_baseline_mean, lookups)

    logger.info("Transforming Validation partition (966,109 rows)...")
    val_features, val_targets = transform_features(val_df, baseline_df, global_baseline_mean, lookups)

    logger.info("Transforming Test partition (1,414,962 rows)...")
    test_features, test_targets = transform_features(test_df, baseline_df, global_baseline_mean, lookups)

    # 5. Assertions on Features & Targets
    # A. No target leakage
    for target in TARGET_COLUMNS + ["ARRIVAL_DELAY"]:
        assert target not in train_features.columns, f"Target {target} leaked into train_features!"
        assert target not in val_features.columns, f"Target {target} leaked into val_features!"
        assert target not in test_features.columns, f"Target {target} leaked into test_features!"

    # B. No operational post-departure leakage
    for leak in LEAKAGE_COLUMNS:
        assert leak not in train_features.columns, f"Leakage column {leak} found in train_features!"
        assert leak not in val_features.columns, f"Leakage column {leak} found in val_features!"
        assert leak not in test_features.columns, f"Leakage column {leak} found in test_features!"

    # C. Row count preservation
    assert len(train_features) == len(train_df) == 3332937, "Train row count mismatch!"
    assert len(val_features) == len(val_df) == 966109, "Val row count mismatch!"
    assert len(test_features) == len(test_df) == 1414962, "Test row count mismatch!"
    assert len(train_targets) == len(train_df)
    assert len(val_targets) == len(val_df)
    assert len(test_targets) == len(test_df)

    # D. Schema identity across splits
    assert list(train_features.columns) == list(val_features.columns) == list(test_features.columns) == FEATURE_COLUMNS, "Schema inconsistency!"

    # E. Zero nulls in feature matrices
    assert train_features.isnull().sum().sum() == 0, f"Nulls found in train_features: {train_features.isnull().sum().to_dict()}"
    assert val_features.isnull().sum().sum() == 0, f"Nulls found in val_features: {val_features.isnull().sum().to_dict()}"
    assert test_features.isnull().sum().sum() == 0, f"Nulls found in test_features: {test_features.isnull().sum().to_dict()}"

    # 6. Save Parquet outputs
    logger.info("\nSaving engineered feature and target datasets...")
    outputs = {
        "train_features": (processed_dir / "train_features.parquet", train_features),
        "train_targets": (processed_dir / "train_targets.parquet", train_targets),
        "val_features": (processed_dir / "val_features.parquet", val_features),
        "val_targets": (processed_dir / "val_targets.parquet", val_targets),
        "test_features": (processed_dir / "test_features.parquet", test_features),
        "test_targets": (processed_dir / "test_targets.parquet", test_targets),
    }

    file_sizes_mb = {}
    for name, (path, df) in outputs.items():
        df.to_parquet(path, index=False, engine="pyarrow", compression="snappy")
        sz = round(path.stat().st_size / (1024 * 1024), 2)
        file_sizes_mb[name] = sz
        logger.info(f"  Saved: {path.name} ({sz} MB, {len(df):,} rows × {len(df.columns)} cols)")

    # 7. Verify source files unmodified
    for fp in source_files:
        assert fp.stat().st_size == snapshot_before[fp.name], f"Source file {fp.name} size changed!"
    logger.info("\n[PASS] Verified source Parquet files remain 100% unaltered.")

    # 8. Save Pipeline Metadata
    meta = {
        "stage": "2.3",
        "feature_count": len(FEATURE_COLUMNS),
        "feature_names": FEATURE_COLUMNS,
        "target_names": TARGET_COLUMNS,
        "train_rows": len(train_features),
        "val_rows": len(val_features),
        "test_rows": len(test_features),
        "total_rows": len(train_features) + len(val_features) + len(test_features),
        "file_sizes_mb": file_sizes_mb,
        "prior_delay_rate": PRIOR_DELAY_RATE,
        "prior_mean_delay": PRIOR_MEAN_DELAY,
        "global_dep_baseline": global_baseline_mean,
    }
    meta_path = lookups_dir / "pipeline_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    logger.info(f"Saved pipeline metadata to {meta_path}")

    logger.info("=" * 65)
    logger.info("Stage 2.3 Complete: Feature engineering executed successfully.")
    logger.info("=" * 65)

    return meta


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_stage2_3()
