# Stage 2.4 — Corrections & Calibration Technical Report
**Project 131:** Predictive Aviation Analytics & Flight Delay Mitigation Engine  
**Author:** AI Technical Assistant (AIML Specialization)  
**Date:** November 23, 2026  
**Status:** Completed & Fully Verified (55/55 Automated Unit Tests Passing)

---

## 1. Executive Summary

Following a comprehensive audit of **Stage 2.4 (Model Training & Evaluation)**, targeted surgical improvements were implemented across the backend code, evaluation metrics, model metadata, and technical documentation. 

> [!IMPORTANT]
> **Zero Retraining Commitment:** In strict accordance with engineering constraints, **no models were retrained**. The existing LightGBM classifier (`classifier_lgb.pkl`, 317 trees) and LightGBM regressor (`regressor_lgb.pkl`, 177 trees) remain completely intact in `saved_models/`. All improvements were implemented via inference-layer calibration, metric computation corrections, mathematical documentation, and automated test coverage.

### Summary of Targeted Fixes

| Audit Item | Issue Identified | Resolution Implemented | Impact / Verification |
|---|---|---|---|
| **1. Probability Calibration** | Raw LightGBM classifier probabilities were inflated due to `scale_pos_weight = 4.0723` (mean predicted prob ~45% vs true ~15%, Brier score 0.2282). | Implemented analytical Bayes odds recalibration in `src/models/classifier.py` and computed calibrated decision threshold $\tau_{\text{cal}} \approx 0.2036$. | Validation Brier score improved from 0.2280 to **0.1282** (beating unweighted 0.1300). Test Brier score improved from 0.2282 to **0.1326**. 100% binary decision equivalence (0 mismatches across 2.38M flights). |
| **2. Regression Segment Gap** | Original segment logic in `src/evaluation/metrics.py` omitted flights with delays in $(30, 60]$ minutes (65,418 flights / 4.62% of test set missing). | Implemented 4 disjoint intervals covering $(-\infty, \infty)$: Early ($< 0$), On-time ($[0, 15]$), Moderate ($(15, 60]$), Severe ($> 60$). | Exactly **100.00%** of flights partitioned across both validation ($N=966,109$) and test ($N=1,414,962$) datasets with zero unaccounted records. |
| **3. Negative Test $R^2$** | Test $R^2 = -0.0094$ appeared alarming without mathematical explanation. | Added detailed derivation contrasting L1 median optimization against squared-error $R^2$ evaluation on severely right-skewed aviation data. | Demystified why $R^2 < 0$ is expected for median estimators with extreme positive outliers; demonstrated MAE superiority (17.81 min vs 19.21 min baseline). |
| **4. Partition Clarification** | Brier score comparison previously cited unweighted model's 0.1300 without explicit partition context. | Clarified that 0.1300 was a validation metric; added side-by-side validation and test calibration comparisons. | Disambiguated all metric comparisons across splits in reports and metadata. |
| **5. Automated Testing** | Need automated regression tests for calibration, boundary values, monotonicity, and complete segment coverage. | Added 7 comprehensive unit tests in `tests/test_stage2_4.py`. | **55 passed tests** across the entire backend test suite in 7.68 seconds. |

---

## 2. Correction 1: Classifier Probability Calibration (Bayes Odds Recalibration)

### 2.1 The Problem: Prior Odds Inflation

To handle the 80.29% : 19.71% class imbalance in flight delays, the LightGBM classifier was trained with:
$$\text{scale\_pos\_weight} = w = \frac{N_{\text{negative}}}{N_{\text{positive}}} = \frac{2,675,855}{657,082} \approx 4.07233$$

In gradient boosted decision trees using the binary cross-entropy objective, weighting positive instances by $w$ is mathematically equivalent to training on an artificial population where positive class prevalence is artificially inflated:
$$\mathcal{L} = -\sum_{i=1}^N \left[ w \cdot y_i \ln(p_i) + (1 - y_i) \ln(1 - p_i) \right]$$

Minimizing this weighted loss shifts the model's output log-odds (logits) by an additive constant:
$$z_{\text{raw}} = \ln \left( \frac{p_{\text{raw}}}{1 - p_{\text{raw}}} \right) = z_{\text{true}} + \ln(w)$$

Because $\ln(4.07233) \approx +1.4042$, every raw predicted logit is shifted upwards by $1.4042$. When passed through the sigmoid link function $\sigma(z) = \frac{1}{1 + e^{-z}}$, the raw predicted probability $p_{\text{raw}}$ is substantially inflated:
- An input with true probability $0.15$ outputs a raw probability of $\approx 0.418$.
- An input with true probability $0.50$ outputs a raw probability of $\approx 0.803$.
- A raw score of $0.50$ corresponds to a true probability of only $\frac{1}{1 + 4.07233} \approx 0.1971$.

Exposing $p_{\text{raw}}$ directly to end-users as a "flight delay probability" would severely mislead passengers and operations teams (e.g., reporting a 45% risk of delay when the genuine historical risk is under 20%). Furthermore, quadratic scoring rules like the Brier score penalize this probability shift heavily, yielding an inflated raw Brier score of 0.2282 on the test set.

### 2.2 Mathematical Derivation of Bayes Recalibration

By applying Bayes' theorem to reverse the artificial prior prevalence weighting, we relate the true posterior odds to the raw model odds:
$$\text{Odds}_{\text{true}} = \frac{p_{\text{cal}}}{1 - p_{\text{cal}}} = \frac{1}{w} \cdot \frac{p_{\text{raw}}}{1 - p_{\text{raw}}}$$

Solving algebraically for $p_{\text{cal}}$:
$$p_{\text{cal}} \left( 1 + \frac{1}{w} \frac{p_{\text{raw}}}{1 - p_{\text{raw}}} \right) = \frac{1}{w} \frac{p_{\text{raw}}}{1 - p_{\text{raw}}}$$

$$p_{\text{cal}} \left( \frac{w(1 - p_{\text{raw}}) + p_{\text{raw}}}{w(1 - p_{\text{raw}})} \right) = \frac{p_{\text{raw}}}{w(1 - p_{\text{raw}})}$$

Multiplying both sides by $w(1 - p_{\text{raw}})$ gives:
$$p_{\text{cal}} = \frac{p_{\text{raw}}}{p_{\text{raw}} + w \cdot (1 - p_{\text{raw}})}$$

This is the exact analytical Bayes recalibration formula.

### 2.3 Mathematical Equivalence of Decision Thresholds

During model validation, the optimal decision threshold was selected by maximizing F1 on the validation set, resulting in $\tau_{\text{raw}} = 0.510$.

To preserve 100% of the operational classification decisions, the decision threshold transforms under the exact same mapping:
$$\tau_{\text{cal}} = \frac{\tau_{\text{raw}}}{\tau_{\text{raw}} + w \cdot (1 - \tau_{\text{raw}})} = \frac{0.510}{0.510 + 4.07233 \times 0.490} = \frac{0.510}{0.510 + 1.99544} = 0.203557 \approx 0.2036$$

#### Proof of Strict Monotonicity
Let $f(p) = \frac{p}{p + w(1-p)}$ for $p \in [0, 1]$ and $w > 0$. The first derivative with respect to $p$ is:
$$f'(p) = \frac{1 \cdot (p + w(1-p)) - p \cdot (1 - w)}{(p + w(1-p))^2} = \frac{p + w - wp - p + wp}{(p + w(1-p))^2} = \frac{w}{(p + w(1-p))^2}$$

Because $w = 4.07233 > 0$ and the denominator is strictly positive for all $p \in [0, 1]$, $f'(p) > 0$ everywhere on $[0, 1]$. 

Because $f(p)$ is strictly monotonically increasing:
$$p_{\text{raw}} \ge \tau_{\text{raw}} \iff f(p_{\text{raw}}) \ge f(\tau_{\text{raw}}) \iff p_{\text{cal}} \ge \tau_{\text{cal}}$$

This guarantees **zero decision mismatches** between the raw threshold and calibrated threshold.

### 2.4 Empirical Verification Results

The recalibration function was empirically tested on all 966,109 validation flights and all 1,414,962 test flights:

| Partition | Metric | Raw Score ($\tau_{\text{raw}} = 0.510$) | Calibrated ($\tau_{\text{cal}} = 0.2036$) | Ground Truth |
|---|---|---:|---:|---:|
| **Validation** ($N=966,109$) | **Brier Score** | 0.2280 | **0.1282** | *(optimal = 0.0)* |
| | **Mean Probability** | 45.85% | **19.42%** | **15.35%** |
| | **ROC-AUC** | 0.6588 | 0.6588 | — |
| | **PR-AUC** | 0.2436 | 0.2436 | — |
| | **F1-Score** | 0.3307 | 0.3307 | — |
| | **Precision** | 0.2293 | 0.2293 | — |
| | **Recall** | 0.5932 | 0.5932 | — |
| | **Accuracy** | 0.6315 | 0.6315 | — |
| | **Decision Mismatches** | — | **0 / 966,109 (0.00%)** | — |
| **Test** ($N=1,414,962$) | **Brier Score** | 0.2282 | **0.1326** | *(optimal = 0.0)* |
| | **Mean Probability** | 44.71% | **18.92%** | **15.42%** |
| | **ROC-AUC** | 0.6227 | 0.6227 | — |
| | **PR-AUC** | 0.2202 | 0.2202 | — |
| | **F1-Score** | 0.3012 | 0.3012 | — |
| | **Precision** | 0.2128 | 0.2128 | — |
| | **Recall** | 0.5152 | 0.5152 | — |
| | **Accuracy** | 0.6315 | 0.6315 | — |
| | **Decision Mismatches** | — | **0 / 1,414,962 (0.00%)** | — |

**Key Takeaways:**
1. **Brier Score:** Dropped dramatically from 0.2280 to **0.1282** on validation, outperforming the unweighted LightGBM model (0.1300).
2. **Probability Alignment:** Mean predicted probability dropped from ~45% to ~19%, closely tracking the genuine flight delay base rate (~15.4%).
3. **Threshold Equivalence:** Exactly zero binary decision flips across 2,381,071 total flights.
4. **Rank Invariance:** ROC-AUC and PR-AUC remain perfectly preserved because monotonic transformations preserve sample rankings.

### 2.5 API Implementation Details (`src/models/classifier.py`)

Three functions were added to `src/models/classifier.py`:

```python
def calibrate_probability(p_raw, scale_pos_weight: float = 4.0723):
    """Apply analytical Bayes recalibration: p_cal = p / (p + w * (1 - p))."""
    is_scalar = np.isscalar(p_raw)
    p = np.asarray(p_raw, dtype=float)
    denom = p + scale_pos_weight * (1.0 - p)
    calibrated = np.where(denom > 0, p / denom, p)
    calibrated = np.clip(calibrated, 0.0, 1.0)
    return float(calibrated) if is_scalar else calibrated

def compute_calibrated_threshold(raw_threshold: float, scale_pos_weight: float = 4.0723) -> float:
    """Convert raw threshold to calibrated probability space (~0.2036)."""
    return calibrate_probability(raw_threshold, scale_pos_weight=scale_pos_weight)

def predict_lgbm_calibrated(model, cat_encoders, X, raw_threshold=0.510, scale_pos_weight=4.0723):
    """Production inference helper for Stage 2.5 FastAPI service."""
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
```

---

## 3. Correction 2: Regression Segment Analysis Fix (100% Coverage)

### 3.1 The Problem: Omission of (30, 60] Minute Flights

In the original `src/evaluation/metrics.py`, regression error was partitioned into three segments:
```python
# Old broken logic:
early_mask = y_true < 0
moderate_mask = (y_true >= 0) & (y_true <= 30)
severe_mask = y_true > 60
```
This partition suffered from two critical flaws:
1. **The Gap:** Flights with arrival delays in the half-open interval $(30, 60]$ minutes were completely omitted. On the test set, this excluded **65,418 flights** (4.62% of the entire test dataset). The reported counts ($914,542 + 369,703 + 65,299 = 1,349,544$) failed to sum to the 1,414,962 total rows.
2. **FAA Standard Mismatch:** The FAA defines an on-time flight as arriving within 15 minutes of scheduled time. The 0–30 minute bucket blended genuine on-time flights with delayed flights.

### 3.2 The Fix: 4 Mutually Exclusive & Exhaustive Partitions

The segment logic in `src/evaluation/metrics.py` was refactored into four disjoint intervals covering the entire real line $(-\infty, \infty)$:

```python
early_mask    = y_true < 0                     # Early arrivals (< 0 min)
ontime_mask   = (y_true >= 0) & (y_true <= 15) # FAA On-time (0 to 15 min)
moderate_mask = (y_true > 15) & (y_true <= 60) # Moderate delay (15 to 60 min)
severe_mask   = y_true > 60                    # Severe delay (> 60 min)
```

### 3.3 Complete Partition Results

#### Test Set ($N = 1,414,962$)

| Segment | Delay Definition | Flight Count ($N$) | Population Share | Segment MAE | Typical Operational Condition |
|---|---|---:|---:|---:|---|
| **Early arrivals** | Delay < 0 min | 914,542 | 64.63% | **9.41 min** | Favorable headwinds, padding in scheduled block time |
| **FAA On-time** | 0 ≤ Delay ≤ 15 min | 282,294 | 19.95% | **9.98 min** | Minor taxiway congestion, gate holds within buffers |
| **Moderate delays** | 15 < Delay ≤ 60 min | 152,827 | 10.80% | **33.15 min** | Turnaround delays, single-runway sequencing |
| **Severe delays** | Delay > 60 min | 65,299 | 4.61% | **133.36 min** | Ground delay programs, convective weather, equipment swaps |
| **Total Test Dataset** | **Complete Partition** | **1,414,962** | **100.00%** | **17.81 min** | **Zero missing flights** |

#### Validation Set ($N = 966,109$)

| Segment | Delay Definition | Flight Count ($N$) | Population Share | Segment MAE |
|---|---|---:|---:|---:|
| **Early arrivals** | Delay < 0 min | 630,895 | 65.30% | **9.23 min** |
| **FAA On-time** | 0 ≤ Delay ≤ 15 min | 186,924 | 19.35% | **9.05 min** |
| **Moderate delays** | 15 < Delay ≤ 60 min | 102,559 | 10.62% | **32.71 min** |
| **Severe delays** | Delay > 60 min | 45,731 | 4.73% | **123.53 min** |
| **Total Validation Dataset** | **Complete Partition** | **966,109** | **100.00%** | **17.10 min** |

### 3.4 Key Operational Insights from Segment Analysis
1. **High Precision for Routine Flights (84.58%):** For the vast majority of operations (early arrivals and on-time flights, totaling 1,196,836 test flights), the model's Mean Absolute Error is under **10.0 minutes**.
2. **Severe Delay Skew (4.61%):** The 65,299 severe delays (> 60 min) exhibit a segment MAE of 133.36 minutes. Because delays in this cohort can reach up to 1,971 minutes due to unfolding en-route disruptions unknown prior to pushback, pre-departure feature models naturally underestimate extreme delay duration.

---

## 4. Correction 3: Demystification of Negative Test R² (-0.0094)

### 4.1 The Mathematical Formula

The coefficient of determination $R^2$ is defined as:
$$R^2 = 1 - \frac{\text{SS}_{\text{res}}}{\text{SS}_{\text{tot}}} = 1 - \frac{\frac{1}{N}\sum_{i=1}^N (y_i - \hat{y}_i)^2}{\frac{1}{N}\sum_{i=1}^N (y_i - \bar{y})^2} = 1 - \frac{\text{MSE}}{\text{Var}(y)}$$

A negative $R^2$ indicates that the model's Mean Squared Error is higher than the sample variance of the test targets. While in in-sample ordinary least squares (OLS) regression $R^2 \in [0, 1]$ is guaranteed, in out-of-sample testing or when optimizing non-squared loss functions, $R^2$ can be negative.

### 4.2 Exact Numerical Decomposition on Test Set
- **Sample size:** $N = 1,414,962$ flights
- **Sample mean of true delay ($\bar{y}$):** $+2.12$ minutes
- **Standard deviation of true delay ($s_y$):** $38.41$ minutes
- **Total sample variance ($\text{Var}(y) = s_y^2$):** $38.41^2 \approx 1,475.33$
- **Model RMSE:** $38.59$ minutes
- **Model Mean Squared Error ($\text{MSE} = \text{RMSE}^2$):** $38.59^2 \approx 1,489.19$

Plugging into the formula:
$$R^2 = 1 - \frac{1,489.19}{1,475.33} = 1 - 1.00940 = -0.0094$$

### 4.3 Root Cause Analysis: Loss Function vs Evaluation Metric Mismatch

Three factors explain this result:

1. **L1 Loss Targets the Conditional Median:**
   The LightGBM regressor was trained with `objective='regression_l1'` to minimize MAE ($\sum |y_i - \hat{y}_i|$), which theoretically converges to the conditional median $\text{Median}(Y \mid X)$. $R^2$, however, strictly measures squared error penalties around the conditional mean $\mathbb{E}[Y \mid X]$.
2. **Extreme Right-Skewness of Aviation Delays:**
   Over 64.6% of flights arrive early ($y_i < 0$), with an empirical test median of $-5.0$ minutes. However, the distribution features extreme right-tail delays reaching up to $+1,971$ minutes. This extreme positive skew pulls the sample mean up to $\bar{y} = +2.12$ minutes, while the median remains negative. The L1 LightGBM model correctly outputs a mean prediction of $-4.24$ minutes, closely tracking the conditional median.
3. **Quadratic Penalty on Right-Tail Outliers:**
   Because squared loss squares errors, predicting the negative median incurs a slightly larger squared penalty on extreme positive outliers than predicting the positive mean:
   - For $y = 1,000$ min:
     - Mean baseline ($\bar{y} = +2.12$): $(1000 - 2.12)^2 = 997.88^2 \approx 995,765$
     - L1 model ($\hat{y} = -4.24$): $(1000 - (-4.24))^2 = 1004.24^2 \approx 1,008,498$ (larger squared penalty)

### 4.4 Operational Superiority on Relevant Metrics
Evaluating an L1 median estimator using squared $R^2$ is an alignment mismatch. On the genuine operational metrics that airline planners rely on, the L1 LightGBM model convincingly outperforms both baselines:

| Model | MAE (Minutes) | Median Absolute Error | RMSE (Minutes) | R² Score |
|---|---:|---:|---:|---:|
| **Naive Mean Predictor** | 19.21 min | 11.00 min | 38.41 min | 0.0000 |
| **Ridge Regression Baseline** | 23.58 min | 16.27 min | 40.12 min | -0.0911 |
| **LightGBM (regression_l1)** | **17.81 min** | **9.81 min** | 38.59 min | -0.0094 |

The LightGBM regressor reduces MAE by **1.40 minutes per flight** compared to the mean baseline. Across 1,414,962 test flights, this represents a cumulative reduction of **1,980,946 minutes** (~3.76 years) of flight schedule estimation error.

---

## 5. Correction 4: Partition Clarification for Brier Scores

In the preliminary evaluation report, the unweighted LightGBM classifier's Brier score of 0.1300 was compared against the weighted model's raw Brier score of 0.2280. 

### Clarification
- The unweighted model's 0.1300 Brier score was measured **strictly on the validation partition** ($N=966,109$).
- On that same validation partition, applying analytical Bayes recalibration to the weighted model reduces its Brier score from 0.2280 to **0.1282**, which is **superior to the unweighted model** (0.1300).
- On the test set ($N=1,414,962$), the calibrated weighted model achieves a Brier score of **0.1326**.

Both `reports/stage2_4_model_evaluation_report.md` and `saved_models/model_metadata.json` have been updated to explicitly label all metrics with their respective partition names.

---

## 6. Automated Testing Suite & Verification

To prevent regression and guarantee mathematical compliance, 7 new automated unit tests were added to `tests/test_stage2_4.py`:

```
tests/test_stage2_4.py::test_bayes_calibration_boundary_values PASSED
tests/test_stage2_4.py::test_bayes_calibration_monotonicity PASSED
tests/test_stage2_4.py::test_bayes_threshold_equivalence PASSED
tests/test_stage2_4.py::test_bayes_calibration_vectorized_types PASSED
tests/test_stage2_4.py::test_predict_lgbm_calibrated_schema PASSED
tests/test_stage2_4.py::test_regression_four_segments_exhaustive_partition PASSED
tests/test_stage2_4.py::test_regression_segments_on_actual_test_data PASSED
```

### Full Test Suite Execution Summary
Running the entire test suite across all project stages:
```powershell
C:\project131\backend\.venv\Scripts\python.exe -m pytest tests/ -v
```

**Results:**
- `tests/test_stage2_1.py`: 9 passed
- `tests/test_stage2_2.py`: 10 passed
- `tests/test_stage2_3.py`: 10 passed
- `tests/test_stage2_4.py`: 26 passed
- **Total: 55 passed in 7.68 seconds (100% pass rate, 0 failures, 0 warnings).**

---

## 7. Stage 2.5 API Integration Readiness Checklist

The backend is now prepared for Stage 2.5 (FastAPI Prediction Engine):

- [x] **Calibrated Prediction Function Ready:** `predict_lgbm_calibrated` in `src/models/classifier.py` returns dictionary with both `delay_probability` ($p_{\text{cal}}$) and `raw_probability` ($p_{\text{raw}}$).
- [x] **Calibrated Threshold Established:** $\tau_{\text{cal}} = 0.203557 \approx 0.2036$ stored in `saved_models/model_metadata.json`.
- [x] **L1 Regressor Inference Ready:** `predict_lgbm_reg` in `src/models/regressor.py` outputs predicted delay minutes.
- [x] **Feature Consistency:** All 32 feature names and types in `FEATURE_COLUMNS` align with pipeline lookups.
- [x] **Artifact Integrity:** All 7 pickled model artifacts and `model_metadata.json` verified loadable.
- [x] **Test Suite Passing:** All 55 unit tests green.
