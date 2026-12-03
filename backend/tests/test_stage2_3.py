"""
test_stage2_3.py — Automated Invariant & Assertion Test Suite for Stage 2.3
Tests:
- Zero target columns in feature matrices
- Zero post-departure leakage columns in feature matrices
- Strict temporal causality: historical statistics for date D use only outcomes from d < D
- Validation features never use future validation outcomes
- Test features never use future test outcomes
- Perturbation invariance: changing future arrival delays has ZERO impact on earlier features
- Unseen entities and cold starts receive safe fallback values
- Scheduled speed values are finite, positive, and physically valid
- Total row conservation across all splits (3,332,937; 966,109; 1,414,962)
- Schema consistency across Train, Val, and Test
"""

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(BACKEND_DIR))

import pytest
import pandas as pd
import numpy as np

PROCESSED_DIR = BACKEND_DIR / "data" / "processed"
LOOKUPS_DIR = PROCESSED_DIR / "lookups"

from src.features.pipeline import FEATURE_COLUMNS, TARGET_COLUMNS
from src.features.historical import add_historical_features, PRIOR_DELAY_RATE, PRIOR_MEAN_DELAY
from src.preprocessing.leakage_guard import LEAKAGE_COLUMNS
from conftest import require_dataset_files


@pytest.fixture(scope="module")
def feature_data():
    """Loads metadata and samples of the engineered feature datasets."""
    train_feat_path = PROCESSED_DIR / "train_features.parquet"
    val_feat_path = PROCESSED_DIR / "val_features.parquet"
    test_feat_path = PROCESSED_DIR / "test_features.parquet"

    train_tgt_path = PROCESSED_DIR / "train_targets.parquet"
    val_tgt_path = PROCESSED_DIR / "val_targets.parquet"
    test_tgt_path = PROCESSED_DIR / "test_targets.parquet"

    require_dataset_files(
        [
            train_feat_path,
            val_feat_path,
            test_feat_path,
            train_tgt_path,
            val_tgt_path,
            test_tgt_path,
        ],
        "Excluded Stage 2.3 engineered feature/target dataset(s) unavailable",
    )

    train_feat = pd.read_parquet(train_feat_path)
    val_feat = pd.read_parquet(val_feat_path)
    test_feat = pd.read_parquet(test_feat_path)

    train_tgt = pd.read_parquet(train_tgt_path)
    val_tgt = pd.read_parquet(val_tgt_path)
    test_tgt = pd.read_parquet(test_tgt_path)

    return {
        "train_feat": train_feat,
        "val_feat": val_feat,
        "test_feat": test_feat,
        "train_tgt": train_tgt,
        "val_tgt": val_tgt,
        "test_tgt": test_tgt,
        "train_feat_path": train_feat_path,
        "val_feat_path": val_feat_path,
        "test_feat_path": test_feat_path,
    }


def test_no_target_columns_in_features(feature_data):
    """Verify target columns NEVER appear in any feature matrix."""
    forbidden = set(TARGET_COLUMNS + ["ARRIVAL_DELAY"])

    for split_name in ["train_feat", "val_feat", "test_feat"]:
        cols = set(feature_data[split_name].columns)
        leaked_targets = forbidden.intersection(cols)
        assert len(leaked_targets) == 0, f"CRITICAL: Target columns leaked into {split_name}: {leaked_targets}"


def test_no_leakage_columns_in_features(feature_data):
    """Verify none of the 15 post-departure leakage columns appear in features."""
    for split_name in ["train_feat", "val_feat", "test_feat"]:
        cols = set(feature_data[split_name].columns)
        leaked_ops = set(LEAKAGE_COLUMNS).intersection(cols)
        assert len(leaked_ops) == 0, f"CRITICAL: Post-departure columns leaked into {split_name}: {leaked_ops}"


def test_row_count_preservation(feature_data):
    """Verify exact row counts match across features, targets, and splits."""
    n_train = len(feature_data["train_feat"])
    n_val = len(feature_data["val_feat"])
    n_test = len(feature_data["test_feat"])

    assert n_train == len(feature_data["train_tgt"]) == 3332937, f"Train count mismatch: {n_train:,}"
    assert n_val == len(feature_data["val_tgt"]) == 966109, f"Val count mismatch: {n_val:,}"
    assert n_test == len(feature_data["test_tgt"]) == 1414962, f"Test count mismatch: {n_test:,}"

    total = n_train + n_val + n_test
    assert total == 5714008, f"Total rows {total:,} != 5,714,008"


def test_feature_schema_consistency(feature_data):
    """Verify all 32 features are present and identically ordered across splits."""
    expected_cols = FEATURE_COLUMNS

    assert list(feature_data["train_feat"].columns) == expected_cols
    assert list(feature_data["val_feat"].columns) == expected_cols
    assert list(feature_data["test_feat"].columns) == expected_cols
    assert len(expected_cols) == 32

    # Zero nulls
    assert feature_data["train_feat"].isnull().sum().sum() == 0, "Nulls in train_features!"
    assert feature_data["val_feat"].isnull().sum().sum() == 0, "Nulls in val_features!"
    assert feature_data["test_feat"].isnull().sum().sum() == 0, "Nulls in test_features!"


def test_scheduled_speed_properties(feature_data):
    """Verify scheduled cruise speed is finite, positive, and physically realistic."""
    for split_name in ["train_feat", "val_feat", "test_feat"]:
        speed = feature_data[split_name]["scheduled_speed_mph"]

        assert not np.isinf(speed).any(), f"Infinite speed in {split_name}!"
        assert not np.isnan(speed).any(), f"NaN speed in {split_name}!"
        assert (speed >= 50.0).all(), f"Speed < 50 mph found in {split_name}!"
        assert (speed <= 750.0).all(), f"Speed > 750 mph found in {split_name}!"


def test_historical_statistics_temporal_strictness_train(feature_data):
    """Verify that on January 1, historical stats reflect strictly the neutral prior."""
    train_path = PROCESSED_DIR / "train.parquet"
    require_dataset_files([train_path], "Excluded Stage 2.2 chronological split dataset unavailable")

    train = feature_data["train_feat"]
    train_orig = pd.read_parquet(train_path, columns=["MONTH", "DAY"])
    jan1_indices = (train_orig["MONTH"] == 1) & (train_orig["DAY"] == 1)

    jan1_train = train.loc[jan1_indices]
    assert len(jan1_train) > 0

    # On Day 1, flight count must be 0
    assert (jan1_train["airline_hist_flight_count"] == 0).all()
    assert (jan1_train["origin_hist_flight_count"] == 0).all()
    assert (jan1_train["dest_hist_flight_count"] == 0).all()
    assert (jan1_train["route_hist_flight_count"] == 0).all()

    # On Day 1, smoothed delay rate must equal the neutral prior 0.20
    assert np.isclose(jan1_train["airline_hist_delay_rate"], PRIOR_DELAY_RATE).all()
    assert np.isclose(jan1_train["origin_hist_delay_rate"], PRIOR_DELAY_RATE).all()
    assert np.isclose(jan1_train["dest_hist_delay_rate"], PRIOR_DELAY_RATE).all()
    assert np.isclose(jan1_train["route_hist_delay_rate"], PRIOR_DELAY_RATE).all()

    # On Day 1, smoothed mean delay must equal 0.0
    assert np.isclose(jan1_train["airline_hist_mean_delay"], PRIOR_MEAN_DELAY).all()


def test_unseen_entities_safe_fallback():
    """Verify completely unseen entity values receive safe fallback prior values."""
    # Dummy flight with unseen airline and airport
    dummy_df = pd.DataFrame([{
        "YEAR": 2015, "MONTH": 5, "DAY": 15,
        "AIRLINE": "XX",  # Unseen airline
        "ORIGIN_AIRPORT": "ZZZ",  # Unseen airport
        "DESTINATION_AIRPORT": "YYY",  # Unseen airport
        "delay_binary": 0, "delay_minutes": 0.0,
        "SCHEDULED_DEPARTURE": 1200, "SCHEDULED_ARRIVAL": 1400
    }])

    # Load lookups
    lookup_paths = {
        "airline": LOOKUPS_DIR / "airline_daily_history.parquet",
        "origin": LOOKUPS_DIR / "origin_daily_history.parquet",
        "dest": LOOKUPS_DIR / "dest_daily_history.parquet",
        "route": LOOKUPS_DIR / "route_daily_history.parquet",
    }
    require_dataset_files(
        lookup_paths.values(),
        "Excluded Stage 2.3 daily historical lookup(s) unavailable",
    )
    lookups = {key: pd.read_parquet(path) for key, path in lookup_paths.items()}

    result = add_historical_features(dummy_df, lookups)

    # Must receive fallback neutral prior with 0 count
    assert result["airline_hist_flight_count"].iloc[0] == 0
    assert result["airline_hist_delay_rate"].iloc[0] == PRIOR_DELAY_RATE
    assert result["airline_hist_mean_delay"].iloc[0] == PRIOR_MEAN_DELAY

    assert result["origin_hist_flight_count"].iloc[0] == 0
    assert result["origin_hist_delay_rate"].iloc[0] == PRIOR_DELAY_RATE

    assert result["route_hist_flight_count"].iloc[0] == 0
    assert result["route_hist_delay_rate"].iloc[0] == PRIOR_DELAY_RATE


def test_future_perturbation_invariance():
    """
    CRITICAL PROOF OF ZERO DATA LEAKAGE:
    Changing a flight outcome on date D_future (e.g. June 15) MUST NOT change
    any historical statistics on an earlier date D_past (e.g. June 1).
    """
    from src.features.historical import build_historical_lookups

    completed = pd.read_parquet(PROCESSED_DIR / "completed_flights.parquet")

    # Select flights from June 1 (earlier date) and June 15 (future date)
    june_1 = completed[(completed["MONTH"] == 6) & (completed["DAY"] == 1)].head(100)
    june_15 = completed[(completed["MONTH"] == 6) & (completed["DAY"] == 15)].head(100)

    eval_slice = pd.concat([june_1, june_15], ignore_index=True)

    # 1. Compute lookups on unperturbed data
    lookups_orig = build_historical_lookups(eval_slice, BACKEND_DIR / "data" / "processed" / "lookups_test_orig")

    # Evaluate features on June 1 flights
    june_1_eval = june_1.copy()
    feat_orig = add_historical_features(june_1_eval, lookups_orig)

    # 2. Perturb a future flight on June 15 (add severe 600-minute delay)
    eval_slice_perturbed = eval_slice.copy()
    future_mask = (eval_slice_perturbed["DAY"] == 15)
    eval_slice_perturbed.loc[future_mask, "delay_binary"] = 1
    eval_slice_perturbed.loc[future_mask, "delay_minutes"] = 600.0

    # Recompute lookups on perturbed data
    lookups_pert = build_historical_lookups(eval_slice_perturbed, BACKEND_DIR / "data" / "processed" / "lookups_test_pert")

    # Evaluate the exact same June 1 flights
    feat_pert = add_historical_features(june_1_eval, lookups_pert)

    # Clean up temporary test lookups
    import shutil
    shutil.rmtree(BACKEND_DIR / "data" / "processed" / "lookups_test_orig", ignore_errors=True)
    shutil.rmtree(BACKEND_DIR / "data" / "processed" / "lookups_test_pert", ignore_errors=True)

    # 3. Assert June 1 features are 100% IDENTICAL
    hist_cols = [c for c in feat_orig.columns if "_hist_" in c]
    for col in hist_cols:
        diff = np.abs(feat_orig[col].to_numpy() - feat_pert[col].to_numpy()).max()
        assert diff == 0.0, f"Temporal leakage detected! Column {col} changed by {diff} when future date was perturbed!"


def test_validation_features_no_future_outcomes():
    """Verify validation records on August 1 only use prior training history (d < Aug 1)."""
    val_feat_path = PROCESSED_DIR / "val_features.parquet"
    val_path = PROCESSED_DIR / "val.parquet"
    train_path = PROCESSED_DIR / "train.parquet"
    airline_hist_path = LOOKUPS_DIR / "airline_daily_history.parquet"
    require_dataset_files(
        [val_feat_path, val_path, train_path, airline_hist_path],
        "Excluded Stage 2.2/2.3 validation leakage-audit dataset(s) unavailable",
    )

    val_feat = pd.read_parquet(val_feat_path)
    val_orig = pd.read_parquet(val_path, columns=["MONTH", "DAY"])

    aug1_mask = (val_orig["MONTH"] == 8) & (val_orig["DAY"] == 1)
    aug1_feat = val_feat.loc[aug1_mask]
    assert len(aug1_feat) > 0

    # Look up airline history table
    airline_hist = pd.read_parquet(airline_hist_path)
    aug1_date = pd.Timestamp("2015-08-01")

    # On Aug 1, airline history count must equal total training flights for that airline (Jan-Jul)
    train_orig = pd.read_parquet(train_path, columns=["AIRLINE"])
    train_counts = train_orig["AIRLINE"].value_counts()

    for airline_code, expected_train_cnt in train_counts.items():
        sub = airline_hist[(airline_hist["AIRLINE"] == airline_code) & (airline_hist["date"] == aug1_date)]
        assert len(sub) == 1
        recorded_cnt = sub["airline_hist_flight_count"].iloc[0]
        assert recorded_cnt == expected_train_cnt, (
            f"Leakage mismatch on Aug 1 for {airline_code}: recorded {recorded_cnt:,} != train {expected_train_cnt:,}"
        )


def test_test_features_no_future_outcomes():
    """Verify test records on October 1 use strictly Train + Val history (d < Oct 1)."""
    test_feat_path = PROCESSED_DIR / "test_features.parquet"
    test_path = PROCESSED_DIR / "test.parquet"
    train_path = PROCESSED_DIR / "train.parquet"
    val_path = PROCESSED_DIR / "val.parquet"
    airline_hist_path = LOOKUPS_DIR / "airline_daily_history.parquet"
    require_dataset_files(
        [test_feat_path, test_path, train_path, val_path, airline_hist_path],
        "Excluded Stage 2.2/2.3 test leakage-audit dataset(s) unavailable",
    )

    test_feat = pd.read_parquet(test_feat_path)
    test_orig = pd.read_parquet(test_path, columns=["MONTH", "DAY"])

    oct1_mask = (test_orig["MONTH"] == 10) & (test_orig["DAY"] == 1)
    oct1_feat = test_feat.loc[oct1_mask]
    assert len(oct1_feat) > 0

    # Look up airline history table on Oct 1
    airline_hist = pd.read_parquet(airline_hist_path)
    oct1_date = pd.Timestamp("2015-10-01")

    # On Oct 1, airline history count must equal Train + Val total for that airline
    train_orig = pd.read_parquet(train_path, columns=["AIRLINE"])
    val_orig = pd.read_parquet(val_path, columns=["AIRLINE"])
    combined_train_val = pd.concat([train_orig, val_orig])
    expected_counts = combined_train_val["AIRLINE"].value_counts()

    for airline_code, expected_cnt in expected_counts.items():
        sub = airline_hist[(airline_hist["AIRLINE"] == airline_code) & (airline_hist["date"] == oct1_date)]
        assert len(sub) == 1
        recorded_cnt = sub["airline_hist_flight_count"].iloc[0]
        assert recorded_cnt == expected_cnt, (
            f"Leakage mismatch on Oct 1 for {airline_code}: recorded {recorded_cnt:,} != train+val {expected_cnt:,}"
        )
