"""
metrics.py — Comprehensive Model Evaluation Metrics for Stage 2.4

Covers both ML tasks:
  - Task A (Classification): P(arrival delay > 15 min)
  - Task B (Regression):     Arrival delay duration in minutes

Beginner-friendly explanation of each metric is included.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score, recall_score,
    accuracy_score, confusion_matrix, average_precision_score,
    brier_score_loss,
    mean_absolute_error, mean_squared_error, r2_score,
    median_absolute_error,
)
import logging

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# CLASSIFICATION METRICS
# ─────────────────────────────────────────────────────────────

def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray = None,
    split_name: str = "split",
) -> dict:
    """
    Compute all classification metrics for binary delay prediction.

    WHY THESE METRICS?
    ------------------
    - ROC-AUC: Measures ranking quality. 0.5 = random guess, 1.0 = perfect.
               Not affected by class imbalance threshold.
    - PR-AUC / Average Precision: Better than ROC-AUC on imbalanced data.
               Focuses on the minority class (delayed flights).
    - F1-Score: Harmonic mean of Precision and Recall. Balances both.
    - Precision: Of flights we predicted 'delayed', how many actually were?
    - Recall:    Of all truly delayed flights, how many did we catch?
    - Brier Score: Probability calibration error (lower is better, 0.0 = perfect).
    - Accuracy: Overall correctness. Can be misleading on imbalanced data
                (a model predicting 'never delayed' gets ~80% accuracy!).

    Args:
        y_true: True binary labels (0 or 1)
        y_pred: Predicted binary labels (0 or 1) after threshold application
        y_prob: Predicted probabilities for class 1 (required for ROC-AUC, PR-AUC, Brier)
        split_name: Label for the split (e.g., "train", "validation", "test")

    Returns:
        Dictionary of metric name → value
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    metrics = {
        "split": split_name,
        "n_samples": int(len(y_true)),
        "n_positive": int(y_true.sum()),
        "n_negative": int((y_true == 0).sum()),
        "positive_rate": round(float(y_true.mean()), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
    }

    if y_prob is not None:
        y_prob = np.asarray(y_prob)
        metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_prob)), 4)
        metrics["pr_auc"] = round(float(average_precision_score(y_true, y_prob)), 4)
        metrics["brier_score"] = round(float(brier_score_loss(y_true, y_prob)), 4)

    # Confusion matrix components
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        tn, fp, fn, tp = 0, 0, 0, 0
    metrics["true_negatives"]  = int(tn)
    metrics["false_positives"] = int(fp)
    metrics["false_negatives"] = int(fn)
    metrics["true_positives"]  = int(tp)

    return metrics


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray = None,
    metric: str = "f1",
) -> tuple:
    """
    Find the probability threshold that maximises the specified metric on
    validation data.

    WHY NOT USE 0.5?
    ----------------
    With an imbalanced dataset (~20% delayed), the classifier is naturally
    more conservative. The raw probability threshold of 0.5 often misses
    many delayed flights (low recall). By tuning the threshold on VALIDATION
    data (never test!), we can find a better trade-off.

    Args:
        y_true: True labels (validation set only)
        y_prob: Predicted probabilities (validation set only)
        thresholds: Array of thresholds to evaluate. Defaults to 0.20–0.60.
        metric: Which metric to maximise: "f1", "precision", "recall"

    Returns:
        (best_threshold, best_metric_value, full_scan_dataframe)
    """
    if thresholds is None:
        thresholds = np.linspace(0.20, 0.60, 81)   # every 0.005

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    results = []
    for t in thresholds:
        y_pred_t = (y_prob >= t).astype(int)
        f1 = f1_score(y_true, y_pred_t, zero_division=0)
        prec = precision_score(y_true, y_pred_t, zero_division=0)
        rec  = recall_score(y_true, y_pred_t, zero_division=0)
        results.append({"threshold": round(float(t), 3), "f1": f1, "precision": prec, "recall": rec})

    scan_df = pd.DataFrame(results)

    if metric == "f1":
        best_idx = scan_df["f1"].idxmax()
    elif metric == "precision":
        best_idx = scan_df["precision"].idxmax()
    elif metric == "recall":
        best_idx = scan_df["recall"].idxmax()
    else:
        raise ValueError(f"Unknown metric: {metric}")

    best_row = scan_df.iloc[best_idx]
    best_threshold = float(best_row["threshold"])
    best_value = float(best_row[metric])

    return best_threshold, best_value, scan_df


# ─────────────────────────────────────────────────────────────
# REGRESSION METRICS
# ─────────────────────────────────────────────────────────────

def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    split_name: str = "split",
) -> dict:
    """
    Compute all regression metrics for delay-minutes prediction.

    WHY THESE METRICS?
    ------------------
    - MAE (Mean Absolute Error): Average absolute error in minutes.
                                 Intuitive: "On average, predictions are off by X min."
    - RMSE (Root Mean Squared Error): Penalises large errors more heavily.
                                      A 90-minute mistake counts much more than a 9-minute one.
    - MedAE (Median Absolute Error): Robust to outliers. The 'typical' prediction error.
    - R² (Coefficient of Determination): 1.0 = perfect, 0.0 = no better than the mean.
                                         Negative = worse than always predicting the mean!

    Args:
        y_true: True delay minutes (may be negative for early arrivals)
        y_pred: Predicted delay minutes
        split_name: Label for the split (e.g., "train", "validation", "test")

    Returns:
        Dictionary of metric name → value
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mae   = mean_absolute_error(y_true, y_pred)
    rmse  = np.sqrt(mean_squared_error(y_true, y_pred))
    medae = median_absolute_error(y_true, y_pred)
    r2    = r2_score(y_true, y_pred)

    # Segment analysis — four mutually exclusive and collectively exhaustive segments
    early_mask    = y_true < 0                     # Early arrivals (< 0 min)
    ontime_mask   = (y_true >= 0) & (y_true <= 15) # FAA On-time (0 to 15 min)
    moderate_mask = (y_true > 15) & (y_true <= 60) # Moderate delay (15 to 60 min)
    severe_mask   = y_true > 60                    # Severe delay (> 60 min)

    metrics = {
        "split": split_name,
        "n_samples": int(len(y_true)),
        "mae_minutes": round(float(mae), 2),
        "rmse_minutes": round(float(rmse), 2),
        "medae_minutes": round(float(medae), 2),
        "r2_score": round(float(r2), 4),
        "mean_true_delay": round(float(np.mean(y_true)), 2),
        "mean_pred_delay": round(float(np.mean(y_pred)), 2),
        "std_true_delay": round(float(np.std(y_true)), 2),
        "std_pred_delay": round(float(np.std(y_pred)), 2),
        # Segment metrics (4 disjoint partitions covering 100% of observations)
        "n_early_arrivals": int(early_mask.sum()),
        "mae_early_arrivals": round(float(mean_absolute_error(y_true[early_mask], y_pred[early_mask])) if early_mask.any() else float("nan"), 2),
        "n_ontime_flights": int(ontime_mask.sum()),
        "mae_ontime_flights": round(float(mean_absolute_error(y_true[ontime_mask], y_pred[ontime_mask])) if ontime_mask.any() else float("nan"), 2),
        "n_moderate_delays": int(moderate_mask.sum()),
        "mae_moderate_delays": round(float(mean_absolute_error(y_true[moderate_mask], y_pred[moderate_mask])) if moderate_mask.any() else float("nan"), 2),
        "n_severe_delays": int(severe_mask.sum()),
        "mae_severe_delays": round(float(mean_absolute_error(y_true[severe_mask], y_pred[severe_mask])) if severe_mask.any() else float("nan"), 2),
    }

    return metrics


# ─────────────────────────────────────────────────────────────
# BASELINE COMPARISON
# ─────────────────────────────────────────────────────────────

def majority_class_baseline(y_true: np.ndarray) -> dict:
    """
    Compute metrics for a naive majority-class classifier.
    This model always predicts 'on-time' (class 0).
    Shows why accuracy alone is a misleading metric.
    """
    y_true = np.asarray(y_true)
    majority = int(np.bincount(y_true.astype(int)).argmax())
    y_pred_naive = np.full(len(y_true), majority)

    return {
        "model": "majority_class_baseline",
        "majority_class": majority,
        "accuracy": round(float(accuracy_score(y_true, y_pred_naive)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred_naive, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred_naive, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred_naive, zero_division=0)), 4),
    }


def mean_predictor_baseline(y_true: np.ndarray) -> dict:
    """
    Compute metrics for a naive mean predictor (always predicts mean delay).
    """
    y_true = np.asarray(y_true, dtype=float)
    mean_val = float(np.mean(y_true))
    y_pred_naive = np.full(len(y_true), mean_val)
    return {
        "model": "mean_predictor_baseline",
        "predicted_value": round(mean_val, 2),
        "mae_minutes": round(float(mean_absolute_error(y_true, y_pred_naive)), 2),
        "rmse_minutes": round(float(np.sqrt(mean_squared_error(y_true, y_pred_naive))), 2),
        "r2_score": 0.0,   # By definition, the mean predictor has R²=0
    }


# ─────────────────────────────────────────────────────────────
# PRETTY PRINTING
# ─────────────────────────────────────────────────────────────

def print_classification_metrics(metrics: dict, title: str = ""):
    sep = "=" * 60
    print(f"\n{sep}")
    if title:
        print(f"  {title}")
        print(sep)
    s = metrics.get("split", "")
    print(f"  Split: {s}  |  N={metrics.get('n_samples', '?'):,}")
    print(f"  Class distribution: 0={metrics.get('n_negative', '?'):,}  1={metrics.get('n_positive', '?'):,}  ({100*metrics.get('positive_rate', 0):.1f}% positive)")
    print()
    print(f"  ROC-AUC:     {metrics.get('roc_auc', 'N/A')}")
    print(f"  PR-AUC:      {metrics.get('pr_auc', 'N/A')}")
    print(f"  Brier Score: {metrics.get('brier_score', 'N/A')}")
    print(f"  Accuracy:    {metrics.get('accuracy', 'N/A')}")
    print(f"  F1-Score:    {metrics.get('f1_score', 'N/A')}")
    print(f"  Precision:   {metrics.get('precision', 'N/A')}")
    print(f"  Recall:      {metrics.get('recall', 'N/A')}")
    print()
    print(f"  Confusion Matrix:")
    print(f"    TN={metrics.get('true_negatives', '?'):,}  FP={metrics.get('false_positives', '?'):,}")
    print(f"    FN={metrics.get('false_negatives', '?'):,}  TP={metrics.get('true_positives', '?'):,}")
    print(sep)


def print_regression_metrics(metrics: dict, title: str = ""):
    sep = "=" * 60
    print(f"\n{sep}")
    if title:
        print(f"  {title}")
        print(sep)
    s = metrics.get("split", "")
    print(f"  Split: {s}  |  N={metrics.get('n_samples', '?'):,}")
    print()
    print(f"  MAE:          {metrics.get('mae_minutes', 'N/A')} min")
    print(f"  RMSE:         {metrics.get('rmse_minutes', 'N/A')} min")
    print(f"  Median AE:    {metrics.get('medae_minutes', 'N/A')} min")
    print(f"  R²:           {metrics.get('r2_score', 'N/A')}")
    print()
    print(f"  Mean true delay: {metrics.get('mean_true_delay', 'N/A')} min")
    print(f"  Mean pred delay: {metrics.get('mean_pred_delay', 'N/A')} min")
    print()
    print(f"  Early arrivals    (< 0 min)   [n={metrics.get('n_early_arrivals', '?'):,}]: MAE={metrics.get('mae_early_arrivals', 'N/A')} min")
    print(f"  On-time flights   (0-15 min)  [n={metrics.get('n_ontime_flights', '?'):,}]: MAE={metrics.get('mae_ontime_flights', 'N/A')} min")
    print(f"  Moderate delays   (15-60 min) [n={metrics.get('n_moderate_delays', '?'):,}]: MAE={metrics.get('mae_moderate_delays', 'N/A')} min")
    print(f"  Severe delays     (> 60 min)  [n={metrics.get('n_severe_delays', '?'):,}]: MAE={metrics.get('mae_severe_delays', 'N/A')} min")
    print(sep)
