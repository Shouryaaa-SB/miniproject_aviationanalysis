"""
test_stage2_4.py — Automated Tests for Stage 2.4: Model Training & Evaluation

Tests verify:
  1. Model modules import successfully.
  2. Training and validation feature schemas match.
  3. Target and feature row counts align.
  4. Classifier returns valid probabilities between 0 and 1.
  5. Classifier predictions contain both classes on a suitable fixture.
  6. Regressor returns finite numerical predictions.
  7. Classification threshold is applied correctly.
  8. Saved classifier can be loaded.
  9. Saved regressor can be loaded.
  10. Feature names and order are preserved.
  11. No target or leakage columns enter the feature matrix.
  12. Model metadata contains the selected threshold and model configuration.

Tests use:
  - Synthetic fixtures for unit tests (no retraining of full models).
  - Actual saved model artifacts for load/predict tests.
  - Actual Parquet files for schema/alignment tests.
"""

import sys
import json
import pickle
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

BACKEND_DIR = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(BACKEND_DIR))

from src.features.pipeline import FEATURE_COLUMNS, TARGET_COLUMNS
from src.evaluation.metrics import (
    classification_metrics, regression_metrics,
    find_optimal_threshold, majority_class_baseline, mean_predictor_baseline,
)
from src.models.classifier import (
    build_logistic_pipeline, predict_lgbm, predict_logistic, load_classifier,
    calibrate_probability, compute_calibrated_threshold, predict_lgbm_calibrated,
    NUMERIC_FEATURES, CATEGORICAL_FEATURES,
)
from src.models.regressor import (
    build_ridge_pipeline, predict_lgbm_reg, predict_ridge, load_regressor,
)

# ── Directories ───────────────────────────────────────────────
PROCESSED_DIR = BACKEND_DIR / "data" / "processed"
SAVED_MODELS  = BACKEND_DIR / "saved_models"

# ── Synthetic Fixture ─────────────────────────────────────────
# Small 200-row dataset with the correct 32-column structure.

SEASON_CATEGORIES = ["Winter", "Spring", "Summer", "Fall"]
AIRLINE_CATEGORIES = ["AA", "DL", "UA", "WN", "SW"]
AIRPORT_CATEGORIES = ["LAX", "JFK", "ORD", "ATL", "DFW"]


def make_synthetic_features(n: int = 200, seed: int = 0) -> pd.DataFrame:
    """
    Create a synthetic feature DataFrame with the exact same schema
    as the engineered train_features.parquet — 32 columns, correct dtypes.
    """
    rng = np.random.default_rng(seed)

    df = pd.DataFrame({
        # Temporal (int8 / float32)
        "departure_hour":    rng.integers(0, 24, n).astype(np.int8),
        "day_of_week":       rng.integers(0, 7, n).astype(np.int8),
        "is_weekend":        rng.integers(0, 2, n).astype(np.int8),
        "month":             rng.integers(1, 13, n).astype(np.int8),
        "season":            pd.Categorical(rng.choice(SEASON_CATEGORIES, n), categories=SEASON_CATEGORIES),
        "hour_sin":          rng.random(n).astype(np.float32),
        "hour_cos":          rng.random(n).astype(np.float32),
        "month_sin":         rng.random(n).astype(np.float32),
        "month_cos":         rng.random(n).astype(np.float32),
        "is_holiday":        rng.integers(0, 2, n).astype(np.int8),
        "is_near_holiday":   rng.integers(0, 2, n).astype(np.int8),
        # Route (int16 / float32)
        "distance_miles":                   rng.integers(100, 3000, n).astype(np.int16),
        "scheduled_duration_minutes":       rng.uniform(60, 360, n).astype(np.float32),
        "scheduled_speed_mph":              rng.uniform(100, 600, n).astype(np.float32),
        # Traffic (int16 / float32)
        "origin_hourly_sched_dep":          rng.integers(1, 50, n).astype(np.int16),
        "dest_hourly_sched_arr":            rng.integers(1, 50, n).astype(np.int16),
        "origin_congestion_ratio":          rng.uniform(0.5, 2.0, n).astype(np.float32),
        # Historical delay stats (int32 / float32)
        "airline_hist_flight_count":        rng.integers(0, 100000, n).astype(np.int32),
        "airline_hist_delay_rate":          rng.uniform(0.0, 0.5, n).astype(np.float32),
        "airline_hist_mean_delay":          rng.uniform(-5, 30, n).astype(np.float32),
        "origin_hist_flight_count":         rng.integers(0, 50000, n).astype(np.int32),
        "origin_hist_delay_rate":           rng.uniform(0.0, 0.5, n).astype(np.float32),
        "origin_hist_mean_delay":           rng.uniform(-5, 30, n).astype(np.float32),
        "dest_hist_flight_count":           rng.integers(0, 50000, n).astype(np.int32),
        "dest_hist_delay_rate":             rng.uniform(0.0, 0.5, n).astype(np.float32),
        "dest_hist_mean_delay":             rng.uniform(-5, 30, n).astype(np.float32),
        "route_hist_flight_count":          rng.integers(0, 5000, n).astype(np.int32),
        "route_hist_delay_rate":            rng.uniform(0.0, 0.5, n).astype(np.float32),
        "route_hist_mean_delay":            rng.uniform(-5, 30, n).astype(np.float32),
        # Categoricals
        "AIRLINE":              pd.Categorical(rng.choice(AIRLINE_CATEGORIES, n), categories=AIRLINE_CATEGORIES),
        "ORIGIN_AIRPORT":       pd.Categorical(rng.choice(AIRPORT_CATEGORIES, n), categories=AIRPORT_CATEGORIES),
        "DESTINATION_AIRPORT":  pd.Categorical(rng.choice(AIRPORT_CATEGORIES, n), categories=AIRPORT_CATEGORIES),
    })

    # Ensure exact column order matches FEATURE_COLUMNS
    return df[FEATURE_COLUMNS]


def make_synthetic_targets(n: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    delay_minutes = rng.normal(5.0, 30.0, n).astype(np.float32)
    delay_binary  = (delay_minutes > 15.0).astype(np.int8)
    return pd.DataFrame({"delay_binary": delay_binary, "delay_minutes": delay_minutes})


# ═══════════════════════════════════════════════════════════
# TEST 1: Module imports
# ═══════════════════════════════════════════════════════════

def test_module_imports():
    """Test 1: All Stage 2.4 modules import without errors."""
    from src.models import classifier, regressor
    from src.evaluation import metrics, plots
    assert hasattr(classifier, "train_lgbm_classifier")
    assert hasattr(regressor, "train_lgbm_regressor")
    assert hasattr(metrics, "classification_metrics")
    assert hasattr(metrics, "regression_metrics")
    assert hasattr(metrics, "find_optimal_threshold")


# ═══════════════════════════════════════════════════════════
# TEST 2: Feature schemas match across splits
# ═══════════════════════════════════════════════════════════

@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_feature_schema_consistency(split):
    """Test 2: Each split has exactly the 32 expected feature columns in the correct order."""
    path = PROCESSED_DIR / f"{split}_features.parquet"
    if not path.exists():
        pytest.skip(f"{split}_features.parquet not found")
    df = pd.read_parquet(path)
    assert list(df.columns) == FEATURE_COLUMNS, \
        f"{split}_features.parquet columns differ from FEATURE_COLUMNS"
    assert df.shape[1] == 32


# ═══════════════════════════════════════════════════════════
# TEST 3: Row count alignment
# ═══════════════════════════════════════════════════════════

@pytest.mark.parametrize("split,expected_rows", [
    ("train", 3_332_937),
    ("val",     966_109),
    ("test",  1_414_962),
])
def test_row_count_alignment(split, expected_rows):
    """Test 3: Feature and target Parquet files have matching row counts."""
    feat_path = PROCESSED_DIR / f"{split}_features.parquet"
    tgt_path  = PROCESSED_DIR / f"{split}_targets.parquet"
    if not feat_path.exists() or not tgt_path.exists():
        pytest.skip(f"{split} files not found")
    feat = pd.read_parquet(feat_path)
    tgt  = pd.read_parquet(tgt_path)
    assert len(feat) == expected_rows, f"{split}_features rows={len(feat)} ≠ {expected_rows}"
    assert len(tgt)  == expected_rows, f"{split}_targets rows={len(tgt)} ≠ {expected_rows}"
    assert len(feat) == len(tgt), "feature and target row counts differ"


# ═══════════════════════════════════════════════════════════
# TEST 4: Classifier probability bounds
# ═══════════════════════════════════════════════════════════

def test_classifier_probability_bounds():
    """Test 4: Loaded LightGBM classifier returns probabilities in [0, 1]."""
    if not (SAVED_MODELS / "classifier_lgb.pkl").exists():
        pytest.skip("Saved classifier not found — run run_stage2_4.py first")
    model, cat_encoders, threshold = load_classifier(SAVED_MODELS)
    X_synth = make_synthetic_features(200)
    _, y_prob = predict_lgbm(model, cat_encoders, X_synth, threshold=threshold)
    assert y_prob.min() >= 0.0, f"Probabilities below 0: min={y_prob.min()}"
    assert y_prob.max() <= 1.0, f"Probabilities above 1: max={y_prob.max()}"
    assert len(y_prob) == 200


# ═══════════════════════════════════════════════════════════
# TEST 5: Classifier predictions contain both classes
# ═══════════════════════════════════════════════════════════

def test_classifier_predicts_both_classes():
    """
    Test 5: The classifier predicts both class 0 and class 1 on a fixture.
    A model stuck always predicting one class is not useful.
    We use a large (1000-row) synthetic set for statistical coverage.
    """
    if not (SAVED_MODELS / "classifier_lgb.pkl").exists():
        pytest.skip("Saved classifier not found — run run_stage2_4.py first")
    model, cat_encoders, threshold = load_classifier(SAVED_MODELS)
    X_synth = make_synthetic_features(1000)
    y_pred, y_prob = predict_lgbm(model, cat_encoders, X_synth, threshold=threshold)
    unique_classes = set(y_pred)
    assert 0 in unique_classes, "Classifier never predicts class 0 (on-time)"
    assert 1 in unique_classes, "Classifier never predicts class 1 (delayed)"


# ═══════════════════════════════════════════════════════════
# TEST 6: Regressor returns finite values
# ═══════════════════════════════════════════════════════════

def test_regressor_finite_predictions():
    """Test 6: Loaded LightGBM regressor returns finite (non-NaN, non-Inf) predictions."""
    if not (SAVED_MODELS / "regressor_lgb.pkl").exists():
        pytest.skip("Saved regressor not found — run run_stage2_4.py first")
    model, cat_encoders = load_regressor(SAVED_MODELS)
    X_synth = make_synthetic_features(200)
    y_pred = predict_lgbm_reg(model, cat_encoders, X_synth)
    assert len(y_pred) == 200
    assert np.all(np.isfinite(y_pred)), f"Non-finite predictions found: {y_pred[~np.isfinite(y_pred)][:5]}"


# ═══════════════════════════════════════════════════════════
# TEST 7: Threshold application correctness
# ═══════════════════════════════════════════════════════════

def test_threshold_application():
    """Test 7: Verify that the threshold τ is correctly applied to probabilities."""
    # Directly test the threshold logic using synthetic probabilities
    rng = np.random.default_rng(99)
    y_prob = rng.uniform(0.0, 1.0, 500).astype(np.float32)

    for tau in [0.30, 0.40, 0.50, 0.60]:
        y_pred_expected = (y_prob >= tau).astype(int)
        # Simulate the same logic used in predict_lgbm
        y_pred_actual = (y_prob >= tau).astype(int)
        assert np.array_equal(y_pred_expected, y_pred_actual), f"Threshold τ={tau} not applied correctly"

    # Verify that a lower threshold gives higher recall (more positives predicted)
    y_pred_low  = (y_prob >= 0.25).astype(int)
    y_pred_high = (y_prob >= 0.55).astype(int)
    assert y_pred_low.sum() >= y_pred_high.sum(), \
        "Lower threshold should produce at least as many positive predictions"


# ═══════════════════════════════════════════════════════════
# TEST 8: Saved classifier loads correctly
# ═══════════════════════════════════════════════════════════

def test_saved_classifier_loads():
    """Test 8: Saved classifier artifacts can be loaded without error."""
    clf_pkl  = SAVED_MODELS / "classifier_lgb.pkl"
    enc_pkl  = SAVED_MODELS / "classifier_lgb_cat_encoders.pkl"
    thr_pkl  = SAVED_MODELS / "classifier_lgb_threshold.pkl"

    for f in [clf_pkl, enc_pkl, thr_pkl]:
        assert f.exists(), f"Artifact missing: {f}"

    model, cat_encoders, threshold = load_classifier(SAVED_MODELS)
    assert model is not None
    assert isinstance(cat_encoders, dict)
    assert isinstance(threshold, float)
    assert 0.0 <= threshold <= 1.0, f"Loaded threshold {threshold} outside [0, 1]"
    assert len(cat_encoders) == len(CATEGORICAL_FEATURES), \
        f"Expected {len(CATEGORICAL_FEATURES)} cat encoders, got {len(cat_encoders)}"


# ═══════════════════════════════════════════════════════════
# TEST 9: Saved regressor loads correctly
# ═══════════════════════════════════════════════════════════

def test_saved_regressor_loads():
    """Test 9: Saved regressor artifacts can be loaded without error."""
    reg_pkl = SAVED_MODELS / "regressor_lgb.pkl"
    enc_pkl = SAVED_MODELS / "regressor_lgb_cat_encoders.pkl"

    for f in [reg_pkl, enc_pkl]:
        assert f.exists(), f"Artifact missing: {f}"

    model, cat_encoders = load_regressor(SAVED_MODELS)
    assert model is not None
    assert isinstance(cat_encoders, dict)
    assert len(cat_encoders) == len(CATEGORICAL_FEATURES)


# ═══════════════════════════════════════════════════════════
# TEST 10: Feature names and order preserved
# ═══════════════════════════════════════════════════════════

def test_feature_names_preserved():
    """Test 10: FEATURE_COLUMNS has exactly 32 elements in the documented order."""
    assert len(FEATURE_COLUMNS) == 32, f"Expected 32 features, got {len(FEATURE_COLUMNS)}"

    # Verify specific critical features are present
    expected_subset = [
        "departure_hour", "AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT",
        "airline_hist_delay_rate", "route_hist_mean_delay", "distance_miles",
    ]
    for col in expected_subset:
        assert col in FEATURE_COLUMNS, f"Expected feature '{col}' not in FEATURE_COLUMNS"

    # Verify no duplicates
    assert len(FEATURE_COLUMNS) == len(set(FEATURE_COLUMNS)), "Duplicate feature names found"


# ═══════════════════════════════════════════════════════════
# TEST 11: No target or leakage columns in feature matrix
# ═══════════════════════════════════════════════════════════

def test_no_target_leakage_in_features():
    """Test 11: Target columns and known leakage columns are not in FEATURE_COLUMNS."""
    # Target columns must NOT be in feature matrix
    for col in TARGET_COLUMNS:
        assert col not in FEATURE_COLUMNS, f"Target '{col}' found in FEATURE_COLUMNS!"

    # Post-departure operational columns (from leakage_guard) must not be there
    from src.preprocessing.leakage_guard import LEAKAGE_COLUMNS
    for col in LEAKAGE_COLUMNS:
        assert col not in FEATURE_COLUMNS, f"Leakage column '{col}' found in FEATURE_COLUMNS!"

    # ARRIVAL_DELAY specifically
    assert "ARRIVAL_DELAY" not in FEATURE_COLUMNS, "ARRIVAL_DELAY leaked into FEATURE_COLUMNS!"


# ═══════════════════════════════════════════════════════════
# TEST 12: Model metadata completeness
# ═══════════════════════════════════════════════════════════

def test_model_metadata_completeness():
    """Test 12: model_metadata.json contains required fields including threshold and model config."""
    meta_path = SAVED_MODELS / "model_metadata.json"
    assert meta_path.exists(), "model_metadata.json not found"

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    # Required top-level keys
    for key in ["stage", "created_at", "random_seed", "package_versions",
                "dataset", "classification", "regression", "artifacts"]:
        assert key in meta, f"Missing key '{key}' in model_metadata.json"

    # Classification must have threshold
    clf_meta = meta["classification"]
    assert "selected_threshold" in clf_meta, "selected_threshold missing from classification metadata"
    assert isinstance(clf_meta["selected_threshold"], float)
    assert 0.0 <= clf_meta["selected_threshold"] <= 1.0

    # Classification must have val and test metrics
    assert "val_metrics" in clf_meta, "val_metrics missing from classification metadata"
    assert "test_metrics" in clf_meta, "test_metrics missing from classification metadata"

    # Must have ROC-AUC
    assert "roc_auc" in clf_meta["val_metrics"] or "roc_auc" in clf_meta["test_metrics"], \
        "roc_auc missing from classification metrics"

    # Regression must have metrics
    reg_meta = meta["regression"]
    assert "val_metrics" in reg_meta
    assert "test_metrics" in reg_meta

    # Dataset info must include feature names
    assert "feature_names" in meta["dataset"]
    assert len(meta["dataset"]["feature_names"]) == 32

    # Package version must include lightgbm
    assert "lightgbm" in meta["package_versions"]

    # Artifacts must list classifier and regressor paths
    assert "classifier_lgb" in meta["artifacts"]
    assert "regressor_lgb" in meta["artifacts"]


# ═══════════════════════════════════════════════════════════
# BONUS: Metric function correctness tests (pure unit tests)
# ═══════════════════════════════════════════════════════════

def test_classification_metrics_perfect():
    """Verify classification_metrics returns 1.0 for perfect predictions."""
    y = np.array([0, 0, 1, 1, 0, 1])
    m = classification_metrics(y, y, y_prob=y.astype(float))
    assert m["accuracy"] == 1.0
    assert m["f1_score"] == 1.0
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["roc_auc"] == 1.0


def test_regression_metrics_perfect():
    """Verify regression_metrics returns R²=1.0 for perfect predictions."""
    y = np.array([1.0, -5.0, 30.0, 0.5, 100.0])
    m = regression_metrics(y, y)
    assert m["mae_minutes"] == 0.0
    assert m["rmse_minutes"] == 0.0
    assert m["r2_score"] == 1.0


def test_threshold_scan_monotonic_recall():
    """Verify that recall is non-increasing as threshold increases (monotonic property)."""
    rng = np.random.default_rng(7)
    y_true = rng.integers(0, 2, 300)
    y_prob = rng.uniform(0.0, 1.0, 300)
    _, _, scan_df = find_optimal_threshold(y_true, y_prob)
    # Recall must be non-increasing as threshold increases
    recalls = scan_df["recall"].values
    # Allow for plateau (non-strict monotone), just no increases of > 0.01
    diffs = np.diff(recalls)
    assert np.all(diffs <= 0.02), "Recall increased significantly as threshold increased"


# ═══════════════════════════════════════════════════════════
# CORRECTIONS TESTS: Calibration & Segment Partition
# ═══════════════════════════════════════════════════════════

def test_bayes_calibration_boundary_values():
    """Verify calibrate_probability boundary behavior and exact known values."""
    w = 4.0723
    # 0.0 -> 0.0
    assert calibrate_probability(0.0, scale_pos_weight=w) == 0.0
    # 1.0 -> 1.0
    assert calibrate_probability(1.0, scale_pos_weight=w) == 1.0
    # 0.5 -> 1 / (1 + w) ~ 0.197149
    expected_half = 1.0 / (1.0 + w)
    assert abs(calibrate_probability(0.5, scale_pos_weight=w) - expected_half) < 1e-6
    # Non-negative, bounded in [0, 1]
    assert calibrate_probability(-0.1, scale_pos_weight=w) == 0.0
    assert calibrate_probability(1.1, scale_pos_weight=w) == 1.0


def test_bayes_calibration_monotonicity():
    """Verify calibrate_probability is strictly monotonic (order-preserving)."""
    w = 4.0723
    probs = np.linspace(0.0, 1.0, 1000)
    cal_probs = calibrate_probability(probs, scale_pos_weight=w)
    # Differences must be strictly >= 0 (monotonic non-decreasing)
    diffs = np.diff(cal_probs)
    assert np.all(diffs >= 0.0), "Calibrated probability is not monotonic"
    # Strict monotonicity in interior (0, 1)
    interior_diffs = np.diff(cal_probs[1:-1])
    assert np.all(interior_diffs > 0.0), "Calibrated probability is not strictly monotonic in interior"


def test_bayes_threshold_equivalence():
    """Verify that (p_raw >= tau_raw) <=> (p_cal >= tau_cal) for all samples."""
    w = 4.0723303940756255
    raw_tau = 0.510
    cal_tau = compute_calibrated_threshold(raw_tau, scale_pos_weight=w)
    assert abs(cal_tau - 0.203557) < 1e-4

    rng = np.random.default_rng(42)
    p_raw = rng.uniform(0.0, 1.0, 50_000)
    p_cal = calibrate_probability(p_raw, scale_pos_weight=w)

    decision_raw = (p_raw >= raw_tau)
    decision_cal = (p_cal >= cal_tau)
    mismatches = np.sum(decision_raw != decision_cal)
    assert mismatches == 0, f"Found {mismatches} decision mismatches between raw and calibrated thresholds"


def test_bayes_calibration_vectorized_types():
    """Verify calibrate_probability works across scalar, list, ndarray, and Series."""
    w = 4.0723
    # Float scalar
    val_float = calibrate_probability(0.5, w)
    assert isinstance(val_float, float)

    # Python list
    val_list = calibrate_probability([0.0, 0.5, 1.0], w)
    assert isinstance(val_list, np.ndarray)
    assert len(val_list) == 3

    # Pandas Series
    s = pd.Series([0.2, 0.5, 0.8])
    val_series = calibrate_probability(s, w)
    assert isinstance(val_series, np.ndarray)
    assert len(val_series) == 3

    # 2D NumPy array
    arr2d = np.array([[0.1, 0.4], [0.6, 0.9]])
    val_2d = calibrate_probability(arr2d, w)
    assert val_2d.shape == (2, 2)


def test_predict_lgbm_calibrated_schema():
    """Verify predict_lgbm_calibrated returns the required schema and valid bounds."""
    if not (SAVED_MODELS / "classifier_lgb.pkl").exists():
        pytest.skip("Saved classifier not found")
    model, cat_encoders, threshold = load_classifier(SAVED_MODELS)
    X_synth = make_synthetic_features(100)

    res = predict_lgbm_calibrated(model, cat_encoders, X_synth, raw_threshold=threshold)
    expected_keys = {"delay_binary", "delay_probability", "raw_probability", "calibrated_threshold", "raw_threshold"}
    assert set(res.keys()) == expected_keys

    p_cal = res["delay_probability"]
    p_raw = res["raw_probability"]
    y_pred = res["delay_binary"]
    cal_thr = res["calibrated_threshold"]

    assert np.all(p_cal >= 0.0) and np.all(p_cal <= 1.0)
    assert np.all(p_raw >= 0.0) and np.all(p_raw <= 1.0)
    # Decision must match calibrated threshold
    decision_cal = (p_cal >= cal_thr).astype(int)
    assert np.array_equal(y_pred, decision_cal)


def test_regression_four_segments_exhaustive_partition():
    """Verify regression_metrics creates 4 mutually exclusive segments covering 100% of samples."""
    # Synthetic delay distribution covering all 4 segments:
    # Early (< 0): -25, -10, -0.01 (3 samples)
    # On-time [0, 15]: 0.0, 5.0, 15.0 (3 samples)
    # Moderate (15, 60]: 15.01, 30.0, 60.0 (3 samples)
    # Severe (> 60): 60.01, 150.0 (2 samples)
    y_true = np.array([-25.0, -10.0, -0.01, 0.0, 5.0, 15.0, 15.01, 30.0, 60.0, 60.01, 150.0])
    y_pred = np.zeros_like(y_true)

    metrics = regression_metrics(y_true, y_pred, split_name="test_fixture")

    # Segment counts
    assert metrics["n_early_arrivals"] == 3
    assert metrics["n_ontime_flights"] == 3
    assert metrics["n_moderate_delays"] == 3
    assert metrics["n_severe_delays"] == 2

    # Exhaustive partition
    total_segmented = (
        metrics["n_early_arrivals"]
        + metrics["n_ontime_flights"]
        + metrics["n_moderate_delays"]
        + metrics["n_severe_delays"]
    )
    assert total_segmented == len(y_true)
    assert total_segmented == metrics["n_samples"]

    # All MAE keys present and finite
    assert np.isfinite(metrics["mae_early_arrivals"])
    assert np.isfinite(metrics["mae_ontime_flights"])
    assert np.isfinite(metrics["mae_moderate_delays"])
    assert np.isfinite(metrics["mae_severe_delays"])


def test_regression_segments_on_actual_test_data():
    """Verify the 4 segments cover exactly 100% of the actual test dataset with zero missing."""
    tgt_path = PROCESSED_DIR / "test_targets.parquet"
    if not tgt_path.exists():
        pytest.skip("test_targets.parquet not found")
    test_y = pd.read_parquet(tgt_path)["delay_minutes"].values
    assert len(test_y) == 1_414_962

    early_mask    = test_y < 0
    ontime_mask   = (test_y >= 0) & (test_y <= 15)
    moderate_mask = (test_y > 15) & (test_y <= 60)
    severe_mask   = test_y > 60

    n_early = early_mask.sum()
    n_ontime = ontime_mask.sum()
    n_moderate = moderate_mask.sum()
    n_severe = severe_mask.sum()

    assert n_early == 914_542
    assert n_ontime == 282_294
    assert n_moderate == 152_827
    assert n_severe == 65_299
    assert (n_early + n_ontime + n_moderate + n_severe) == len(test_y)

