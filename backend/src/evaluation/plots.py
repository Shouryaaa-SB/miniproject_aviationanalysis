"""
plots.py — Evaluation Visualizations for Stage 2.4

Saves all figures to: reports/figures/

Requires matplotlib and seaborn. If unavailable, falls back gracefully.
"""

import numpy as np
import pandas as pd
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ── Lazy matplotlib import (graceful fallback) ────────────────
def _get_plt():
    try:
        import matplotlib
        matplotlib.use("Agg")   # Non-interactive backend (no display needed)
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        return None


FIGURES_DIR = Path("C:/project131/backend/reports/figures")


def save_fig(plt, name: str, figures_dir: Path = FIGURES_DIR):
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / name
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    logger.info(f"  Saved figure: {path}")
    return str(path)


# ─────────────────────────────────────────────────────────────
# CLASSIFICATION PLOTS
# ─────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    tn: int, fp: int, fn: int, tp: int,
    title: str = "Confusion Matrix",
    figures_dir: Path = FIGURES_DIR,
) -> Optional[str]:
    """Plot and save the confusion matrix heatmap."""
    plt = _get_plt()
    if plt is None:
        logger.warning("matplotlib not available; skipping confusion matrix plot")
        return None

    cm = np.array([[tn, fp], [fn, tp]])
    total = cm.sum()
    cm_pct = cm / total * 100

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)

    labels = [["True Negatives\n(On-time → On-time)", "False Positives\n(On-time → Delayed)"],
              ["False Negatives\n(Delayed → On-time)", "True Positives\n(Delayed → Delayed)"]]

    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)",
                    ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=10)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted On-time", "Predicted Delayed"])
    ax.set_yticklabels(["Actual On-time", "Actual Delayed"])
    ax.set_title(title, fontsize=13, fontweight="bold")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    return save_fig(plt, "confusion_matrix.png", figures_dir)


def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    roc_auc: float,
    figures_dir: Path = FIGURES_DIR,
) -> Optional[str]:
    """Plot and save the ROC curve."""
    plt = _get_plt()
    if plt is None:
        return None
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, color="steelblue", lw=2, label=f"LightGBM ROC (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Guess (AUC = 0.50)")
    ax.fill_between(fpr, tpr, alpha=0.1, color="steelblue")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curve — Flight Delay Classifier (Test Set)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    return save_fig(plt, "roc_curve.png", figures_dir)


def plot_pr_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    pr_auc: float,
    figures_dir: Path = FIGURES_DIR,
) -> Optional[str]:
    """Plot and save the Precision-Recall curve."""
    plt = _get_plt()
    if plt is None:
        return None
    from sklearn.metrics import precision_recall_curve

    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    baseline = y_true.mean()

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall, precision, color="darkorange", lw=2, label=f"LightGBM PR (AUC = {pr_auc:.4f})")
    ax.axhline(y=baseline, color="k", linestyle="--", lw=1,
               label=f"Random Guess (baseline = {baseline:.3f})")
    ax.fill_between(recall, precision, alpha=0.1, color="darkorange")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve — Flight Delay Classifier (Test Set)", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    return save_fig(plt, "precision_recall_curve.png", figures_dir)


def plot_threshold_scan(
    scan_df: pd.DataFrame,
    best_threshold: float,
    figures_dir: Path = FIGURES_DIR,
) -> Optional[str]:
    """Plot F1, Precision, Recall vs decision threshold."""
    plt = _get_plt()
    if plt is None:
        return None

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(scan_df["threshold"], scan_df["f1"],        color="steelblue",  lw=2, label="F1-Score")
    ax.plot(scan_df["threshold"], scan_df["precision"], color="darkorange", lw=2, label="Precision")
    ax.plot(scan_df["threshold"], scan_df["recall"],    color="green",      lw=2, label="Recall")
    ax.axvline(x=best_threshold, color="red", linestyle="--", lw=2,
               label=f"Best Threshold = {best_threshold:.3f}")
    ax.axvline(x=0.5, color="gray", linestyle=":", lw=1.5, label="Default Threshold = 0.50")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Threshold Selection — Validation Set", fontsize=13, fontweight="bold")
    ax.legend(loc="center right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0.20, 0.60])
    ax.set_ylim([0.0, 1.0])

    return save_fig(plt, "threshold_scan.png", figures_dir)


# ─────────────────────────────────────────────────────────────
# REGRESSION PLOTS
# ─────────────────────────────────────────────────────────────

def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample_size: int = 20000,
    figures_dir: Path = FIGURES_DIR,
) -> Optional[str]:
    """Scatter plot of actual vs predicted delay minutes (sampled for visibility)."""
    plt = _get_plt()
    if plt is None:
        return None

    rng = np.random.default_rng(42)
    idx = rng.choice(len(y_true), size=min(sample_size, len(y_true)), replace=False)
    yt = y_true[idx]
    yp = y_pred[idx]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(yt, yp, alpha=0.15, s=5, color="steelblue", rasterized=True)
    lims = [min(yt.min(), yp.min()) - 5, max(yt.max(), yp.max()) + 5]
    ax.plot(lims, lims, "r--", lw=1.5, label="Perfect Prediction (y = x)")
    ax.set_xlim([-100, min(300, lims[1])])
    ax.set_ylim([-100, min(300, lims[1])])
    ax.set_xlabel("Actual Delay (minutes)")
    ax.set_ylabel("Predicted Delay (minutes)")
    ax.set_title("Actual vs Predicted Delay — LightGBM Regressor (Test Set)", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.text(0.05, 0.95, f"n={sample_size:,} sampled", transform=ax.transAxes,
            fontsize=9, verticalalignment='top', color='gray')

    return save_fig(plt, "actual_vs_predicted.png", figures_dir)


def plot_residual_distribution(
    residuals: np.ndarray,
    figures_dir: Path = FIGURES_DIR,
) -> Optional[str]:
    """Histogram of prediction residuals (actual - predicted)."""
    plt = _get_plt()
    if plt is None:
        return None

    fig, ax = plt.subplots(figsize=(9, 5))
    clip_low, clip_high = np.percentile(residuals, 1), np.percentile(residuals, 99)
    clipped = residuals[(residuals >= clip_low) & (residuals <= clip_high)]

    ax.hist(clipped, bins=100, color="steelblue", alpha=0.75, edgecolor="white", linewidth=0.3)
    ax.axvline(x=0, color="red", linestyle="--", lw=2, label="Zero Error")
    ax.axvline(x=float(np.mean(residuals)), color="orange", linestyle="-.", lw=1.5,
               label=f"Mean Residual = {np.mean(residuals):.2f} min")
    ax.set_xlabel("Residual (Actual − Predicted) in Minutes")
    ax.set_ylabel("Count")
    ax.set_title("Residual Distribution — LightGBM Regressor (Test Set)\n[Plotted: 1st–99th percentile]",
                 fontsize=12, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    return save_fig(plt, "residual_distribution.png", figures_dir)


def plot_residuals_vs_predicted(
    y_pred: np.ndarray,
    residuals: np.ndarray,
    sample_size: int = 20000,
    figures_dir: Path = FIGURES_DIR,
) -> Optional[str]:
    """Scatter plot of residuals vs predicted values."""
    plt = _get_plt()
    if plt is None:
        return None

    rng = np.random.default_rng(42)
    idx = rng.choice(len(y_pred), size=min(sample_size, len(y_pred)), replace=False)
    yp = y_pred[idx]
    res = residuals[idx]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(yp, res, alpha=0.1, s=5, color="steelblue", rasterized=True)
    ax.axhline(y=0, color="red", linestyle="--", lw=1.5)
    ax.set_xlim([-30, min(200, np.percentile(yp, 99))])
    ax.set_ylim([max(-200, np.percentile(res, 1)), min(300, np.percentile(res, 99))])
    ax.set_xlabel("Predicted Delay (minutes)")
    ax.set_ylabel("Residual (Actual − Predicted) in Minutes")
    ax.set_title("Residuals vs Predicted Delay — LightGBM Regressor (Test Set)", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.text(0.05, 0.95, f"n={sample_size:,} sampled", transform=ax.transAxes,
            fontsize=9, verticalalignment='top', color='gray')

    return save_fig(plt, "residuals_vs_predicted.png", figures_dir)


def plot_feature_importance(
    feature_names: list,
    importances: np.ndarray,
    title: str = "Feature Importance",
    top_n: int = 25,
    fname: str = "feature_importance.png",
    figures_dir: Path = FIGURES_DIR,
) -> Optional[str]:
    """Horizontal bar chart of feature importances (top N)."""
    plt = _get_plt()
    if plt is None:
        return None

    idx = np.argsort(importances)[-top_n:]
    names = [feature_names[i] for i in idx]
    vals = importances[idx]

    fig, ax = plt.subplots(figsize=(9, max(6, top_n * 0.3)))
    colors = ["steelblue" if v < vals.max() * 0.8 else "darkorange" for v in vals]
    ax.barh(names, vals, color=colors, edgecolor="white")
    ax.set_xlabel("Importance (split count)")
    ax.set_title(f"{title} (Top {top_n} features)", fontsize=12, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3)

    return save_fig(plt, fname, figures_dir)
