"""
classifier.py — Binary Flight Delay Classifier (Stage 2.4)

Task A: Predict whether a completed flight will arrive more than 15 minutes late.
Target: delay_binary (1 = delayed >15 min, 0 = on-time)

Two models:
  1. Baseline: Logistic Regression with StandardScaler + OrdinalEncoder
  2. Primary:  LightGBM Classifier with native categorical support

Beginner note:
  Logistic Regression needs numbers — categories like "AA" (American Airlines)
  must be converted to integers first (OrdinalEncoder). It also needs features
  on the same scale (StandardScaler: subtract mean, divide by std deviation).

  LightGBM is a gradient-boosted decision tree. It handles categories natively
  and doesn't need scaling. It also handles the class imbalance via
  'scale_pos_weight': rare class (delayed) gets more weight in training.
"""

import numpy as np
import pandas as pd
import pickle
import logging
from pathlib import Path
from typing import Optional, Tuple, List

import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

logger = logging.getLogger(__name__)

# ─── Reproducibility ──────────────────────────────────────────
RANDOM_SEED = 42

# ─── Feature column groups (from pipeline.py) ─────────────────
NUMERIC_FEATURES = [
    "departure_hour", "day_of_week", "is_weekend", "month",
    "hour_sin", "hour_cos", "month_sin", "month_cos",
    "is_holiday", "is_near_holiday",
    "distance_miles", "scheduled_duration_minutes", "scheduled_speed_mph",
    "origin_hourly_sched_dep", "dest_hourly_sched_arr", "origin_congestion_ratio",
    "airline_hist_flight_count", "airline_hist_delay_rate", "airline_hist_mean_delay",
    "origin_hist_flight_count", "origin_hist_delay_rate", "origin_hist_mean_delay",
    "dest_hist_flight_count", "dest_hist_delay_rate", "dest_hist_mean_delay",
    "route_hist_flight_count", "route_hist_delay_rate", "route_hist_mean_delay",
]
CATEGORICAL_FEATURES = ["season", "AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT"]

# ─── LightGBM uses integer codes for categories ───────────────
CATEGORICAL_FEATURES_LGB = CATEGORICAL_FEATURES   # will be integer-encoded


def _prepare_lgb_X(
    X: pd.DataFrame,
    cat_encoders: Optional[dict] = None,
    fit: bool = False,
) -> Tuple[np.ndarray, dict]:
    """
    Convert categorical columns to integer codes for LightGBM native support.

    LightGBM can use categorical features natively — no one-hot encoding needed.
    We just convert strings to integer codes using an OrdinalEncoder.

    Args:
        X: Feature DataFrame
        cat_encoders: Dict of fitted OrdinalEncoders (None → create new, fit=True)
        fit: If True, fit new encoders on X. If False, transform using existing encoders.

    Returns:
        (X_array, cat_encoders_dict)
    """
    X_copy = X.copy()

    if cat_encoders is None:
        cat_encoders = {}

    for col in CATEGORICAL_FEATURES:
        # Use .to_numpy() — pandas 3.x with pyarrow backing returns ArrowStringArray
        # which does NOT support .reshape(). Force a plain numpy array first.
        col_vals = np.array(X_copy[col].astype(str).to_numpy(), dtype=object).reshape(-1, 1)
        if fit:
            enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, dtype=np.float64)
            X_copy[col] = enc.fit_transform(col_vals).astype(np.int32)
            cat_encoders[col] = enc
        else:
            enc = cat_encoders[col]
            X_copy[col] = enc.transform(col_vals).astype(np.int32)

    return X_copy.to_numpy(dtype=np.float64, na_value=0.0), cat_encoders


# ─────────────────────────────────────────────────────────────
# BASELINE: Logistic Regression
# ─────────────────────────────────────────────────────────────

def build_logistic_pipeline() -> Pipeline:
    """
    Build a scikit-learn Pipeline for Logistic Regression.

    Why Pipeline?
    -------------
    A Pipeline chains preprocessing and the model into one object.
    When we call .fit(X_train, y_train), it:
      1. Fits the encoders and scaler on training data only.
      2. Fits the Logistic Regression on the transformed data.
    When we call .predict(X_val), it automatically applies the SAME
    fitted transformations — no risk of accidentally re-fitting on val data.

    Why class_weight='balanced'?
    ----------------------------
    Our data has ~80% on-time and ~20% delayed. Without correction, the model
    maximises accuracy by leaning towards 'on-time'. 'balanced' automatically
    sets higher loss for misclassifying the minority class (delayed flights).
    """
    preprocessor = ColumnTransformer(transformers=[
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL_FEATURES),
    ], remainder="drop")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            C=1.0,              # Regularisation strength (1/lambda). Lower = more regularisation.
            max_iter=1000,
            solver="saga",      # Efficient solver for large datasets (supports L1/L2).
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )),
    ])

    return pipeline


def train_logistic_classifier(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> Pipeline:
    """
    Train the Logistic Regression classifier.

    Important: We fit the pipeline ONLY on training data. Validation data
    is passed for reference in the future but NOT used for fitting.

    Args:
        X_train: Training feature DataFrame (3.3M rows)
        y_train: Training binary labels
        X_val:   Validation feature DataFrame (for post-train evaluation)
        y_val:   Validation binary labels

    Returns:
        Fitted sklearn Pipeline
    """
    logger.info("Training Logistic Regression baseline classifier...")
    logger.info(f"  Training on {len(X_train):,} rows × {X_train.shape[1]} features")
    logger.info(f"  Validation: {len(X_val):,} rows")

    pipeline = build_logistic_pipeline()
    pipeline.fit(X_train, y_train)

    logger.info("  Logistic Regression training complete.")
    return pipeline


# ─────────────────────────────────────────────────────────────
# PRIMARY: LightGBM Classifier
# ─────────────────────────────────────────────────────────────

def train_lgbm_classifier(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    scale_pos_weight: float = 4.0723,
    use_class_weight: bool = True,
    n_estimators: int = 1000,
    num_leaves: int = 63,
    learning_rate: float = 0.05,
    early_stopping_rounds: int = 50,
) -> Tuple[lgb.LGBMClassifier, dict]:
    """
    Train a LightGBM Classifier with native categorical support.

    Why LightGBM?
    -------------
    LightGBM (Light Gradient Boosting Machine) builds decision trees one by one,
    where each new tree learns to correct the mistakes of the previous ones.
    It's very fast (even on 3M rows) and handles categorical features natively.

    Why scale_pos_weight?
    ---------------------
    Our dataset has ~4× more on-time than delayed flights. scale_pos_weight=4.07
    tells LightGBM: "Treat each delayed flight as if it were 4.07 delayed flights".
    This prevents the model from just always predicting 'on-time'.

    Why early stopping?
    -------------------
    We set n_estimators=1000 trees, but we stop training as soon as validation
    loss stops improving. This prevents over-fitting and saves time.

    Args:
        X_train, y_train: Training data
        X_val, y_val: Validation data for early stopping
        scale_pos_weight: Ratio of negative to positive class samples
        use_class_weight: If False, trains unweighted (for comparison)
        n_estimators: Max number of boosting rounds
        num_leaves: Controls model complexity. More leaves = more complex.
        learning_rate: Step size per tree. Lower = slower but potentially better.
        early_stopping_rounds: Stop if no improvement for this many rounds.

    Returns:
        (fitted_model, cat_encoders_dict)
    """
    spw_actual = scale_pos_weight if use_class_weight else 1.0
    logger.info(f"\nTraining LightGBM Classifier (use_class_weight={use_class_weight})...")
    logger.info(f"  scale_pos_weight: {spw_actual:.4f}")
    logger.info(f"  Max rounds: {n_estimators}, Early stop: {early_stopping_rounds} rounds")
    logger.info(f"  num_leaves: {num_leaves}, learning_rate: {learning_rate}")

    # Encode categoricals for LightGBM
    X_train_arr, cat_encoders = _prepare_lgb_X(X_train, fit=True)
    X_val_arr, _ = _prepare_lgb_X(X_val, cat_encoders=cat_encoders, fit=False)

    # Determine category column positions (by index in feature list)
    from src.features.pipeline import FEATURE_COLUMNS
    cat_indices = [FEATURE_COLUMNS.index(c) for c in CATEGORICAL_FEATURES]

    model = lgb.LGBMClassifier(
        objective="binary",
        learning_rate=learning_rate,
        n_estimators=n_estimators,
        num_leaves=num_leaves,
        scale_pos_weight=spw_actual,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        min_child_samples=50,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbosity=-1,
    )

    callbacks = [
        lgb.early_stopping(stopping_rounds=early_stopping_rounds, first_metric_only=True, verbose=True),
        lgb.log_evaluation(period=100),
    ]

    model.fit(
        X_train_arr,
        y_train,
        eval_X=X_val_arr,
        eval_y=y_val,
        eval_metric="auc",
        categorical_feature=cat_indices,
        callbacks=callbacks,
    )

    n_actual_trees = model.best_iteration_ if model.best_iteration_ else model.n_estimators_
    logger.info(f"  Training finished. Best iteration: {n_actual_trees}")

    return model, cat_encoders


# ─────────────────────────────────────────────────────────────
# PREDICTION & CALIBRATION HELPERS
# ─────────────────────────────────────────────────────────────

DEFAULT_SCALE_POS_WEIGHT = 4.0723303940756255


def calibrate_probability(
    p_raw: np.ndarray | float,
    scale_pos_weight: float = 4.0723,
) -> np.ndarray | float:
    """
    Apply analytical Bayes recalibration to probabilities produced by a model
    trained with class weighting (scale_pos_weight).

    Formula:
        p_calibrated = p_raw / (p_raw + scale_pos_weight * (1.0 - p_raw))

    Mathematical Basis:
        When a binary classifier is trained with positive class weight w = scale_pos_weight,
        the optimized loss function shifts predicted log-odds upward:
            logit(p_raw) = logit(p_true) + ln(w)
        Inverting this transformation recovers the true calibrated posterior probability:
            odds_cal = odds_raw / w = (p_raw / (1 - p_raw)) / w
            p_cal = odds_cal / (1 + odds_cal) = p_raw / (p_raw + w * (1 - p_raw))

    Threshold Transformation:
        The raw decision boundary tau_raw converts under the exact same mapping:
            tau_cal = tau_raw / (tau_raw + w * (1.0 - tau_raw))
        For tau_raw = 0.510 and w = 4.0723:
            tau_cal = 0.510 / (0.510 + 4.0723 * 0.490) = 0.203557 (~0.2036).
        Because the transformation is strictly monotonic, for all p in [0, 1]:
            (p_raw >= tau_raw) <=> (p_cal >= tau_cal)
        This guarantees 100% mathematical equivalence of binary decisions.

    Boundary Cases:
        p_raw = 0.0 -> p_cal = 0.0
        p_raw = 1.0 -> p_cal = 1.0
        p_raw = 0.5 -> p_cal = 1 / (1 + w) ~ 0.1971 (reflects true ~19.7% train base rate)

    Assumptions & Limitations:
        1. Assumes the classifier's feature space log-odds shift is uniformly proportional
           to ln(w) across the domain (standard Bayes rule under proportional prior shift).
        2. Does not correct non-linear calibration distortions inherent in tree boundaries
           (e.g., probability saturation near 0 and 1).
    """
    is_scalar = np.isscalar(p_raw)
    p = np.asarray(p_raw, dtype=float)

    denom = p + scale_pos_weight * (1.0 - p)
    calibrated = np.where(denom > 0, p / denom, p)
    calibrated = np.clip(calibrated, 0.0, 1.0)

    return float(calibrated) if is_scalar else calibrated


def compute_calibrated_threshold(
    raw_threshold: float,
    scale_pos_weight: float = 4.0723,
) -> float:
    """
    Convert a decision threshold from raw-score space to calibrated-probability space.
    """
    return calibrate_probability(raw_threshold, scale_pos_weight=scale_pos_weight)


def predict_lgbm(
    model: lgb.LGBMClassifier,
    cat_encoders: dict,
    X: pd.DataFrame,
    threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate predictions from a trained LightGBM classifier.

    Args:
        model: Fitted LGBMClassifier
        cat_encoders: Dict of fitted OrdinalEncoders (from training)
        X: Feature DataFrame
        threshold: Decision boundary (default 0.5; tune on validation)

    Returns:
        (y_pred_binary, y_prob_class1)
    """
    X_arr, _ = _prepare_lgb_X(X, cat_encoders=cat_encoders, fit=False)
    y_prob = model.predict_proba(X_arr)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    return y_pred, y_prob


def predict_lgbm_calibrated(
    model: lgb.LGBMClassifier,
    cat_encoders: dict,
    X: pd.DataFrame,
    raw_threshold: float = 0.510,
    scale_pos_weight: float = 4.0723,
) -> dict:
    """
    Production inference helper for the FastAPI prediction layer (Stage 2.5).

    Returns a structured dictionary containing:
      - delay_binary: int / ndarray (0 or 1), the binary delay classification.
      - delay_probability: float / ndarray in [0.0, 1.0], calibrated posterior probability.
      - raw_probability: float / ndarray, raw uncalibrated model score (retained for internal logging/debugging).
      - calibrated_threshold: float, converted decision threshold (~0.2036).
      - raw_threshold: float, original decision threshold (0.510).
    """
    y_pred, p_raw = predict_lgbm(model, cat_encoders, X, threshold=raw_threshold)
    p_cal = calibrate_probability(p_raw, scale_pos_weight=scale_pos_weight)
    cal_thr = compute_calibrated_threshold(raw_threshold, scale_pos_weight=scale_pos_weight)

    return {
        "delay_binary": y_pred,
        "delay_probability": p_cal,
        "raw_probability": p_raw,
        "calibrated_threshold": cal_thr,
        "raw_threshold": raw_threshold,
    }


def predict_logistic(
    pipeline: Pipeline,
    X: pd.DataFrame,
    threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate predictions from a trained Logistic Regression pipeline.

    Returns:
        (y_pred_binary, y_prob_class1)
    """
    y_prob = pipeline.predict_proba(X)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    return y_pred, y_prob


# ─────────────────────────────────────────────────────────────
# SERIALIZATION
# ─────────────────────────────────────────────────────────────

def save_classifier(
    model: lgb.LGBMClassifier,
    cat_encoders: dict,
    save_dir: Path,
    threshold: float,
) -> dict:
    """
    Save the trained LightGBM classifier and its encoders.

    Saves:
      - classifier_lgb.pkl: Fitted LGBMClassifier object
      - classifier_lgb_cat_encoders.pkl: Categorical encoders required at predict time
      - classifier_lgb_threshold.pkl: Selected decision threshold

    Returns:
        Dict of artifact paths
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    model_path = save_dir / "classifier_lgb.pkl"
    enc_path   = save_dir / "classifier_lgb_cat_encoders.pkl"
    thr_path   = save_dir / "classifier_lgb_threshold.pkl"

    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    with open(enc_path, "wb") as f:
        pickle.dump(cat_encoders, f)
    with open(thr_path, "wb") as f:
        pickle.dump(threshold, f)

    logger.info(f"  Saved classifier:        {model_path}")
    logger.info(f"  Saved cat encoders:      {enc_path}")
    logger.info(f"  Saved threshold ({threshold:.3f}): {thr_path}")

    return {
        "classifier_lgb": str(model_path),
        "classifier_lgb_cat_encoders": str(enc_path),
        "classifier_lgb_threshold": str(thr_path),
    }


def save_logistic_pipeline(pipeline: Pipeline, save_dir: Path) -> str:
    """Save the logistic regression baseline pipeline."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    path = save_dir / "classifier_logistic.pkl"
    with open(path, "wb") as f:
        pickle.dump(pipeline, f)
    logger.info(f"  Saved logistic pipeline: {path}")
    return str(path)


def load_classifier(save_dir: Path) -> Tuple[lgb.LGBMClassifier, dict, float]:
    """
    Load the saved LightGBM classifier and its artifacts.

    Returns:
        (model, cat_encoders, threshold)
    """
    save_dir = Path(save_dir)
    with open(save_dir / "classifier_lgb.pkl", "rb") as f:
        model = pickle.load(f)
    with open(save_dir / "classifier_lgb_cat_encoders.pkl", "rb") as f:
        cat_encoders = pickle.load(f)
    with open(save_dir / "classifier_lgb_threshold.pkl", "rb") as f:
        threshold = pickle.load(f)
    return model, cat_encoders, threshold
