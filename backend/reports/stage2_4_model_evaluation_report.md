# Stage 2.4 — Model Training & Evaluation Report
**Project:** Predictive Aviation Analytics & Flight Delay Mitigation Engine
**Generated:** 2026-11-22 20:33 UTC
**Total runtime:** 12.9 minutes

---

## 1. Overview

Stage 2.4 trains and evaluates machine learning models for two prediction tasks:

| Task | Type | Target | Primary Metrics |
|---|---|---|---|
| A | Classification | `delay_binary` (1 if delay > 15 min) | ROC-AUC, PR-AUC, F1-Score |
| B | Regression | `delay_minutes` (continuous) | MAE, RMSE, R² |

> [!IMPORTANT]
> The test set was used **only once**, after threshold and model selection were finalized using the validation set. No test-set information influenced any training or threshold tuning decision.

---

## 2. Dataset Verification

| Split | Rows | Features | Date Range |
|---|---:|---:|---|
| Train | 3,332,937 | 32 | 2015-01-01 – 2015-07-31 |
| Validation | 966,109 | 32 | 2015-08-01 – 2015-09-30 |
| Test | 1,414,962 | 32 | 2015-10-01 – 2015-12-31 |

**Pre-training checks (all passed):** Zero nulls, zero inf, no target leakage, schema identical across splits.

**Class distribution (training set):**
- Class 0 (on-time): 2,675,855 (80.29%)
- Class 1 (delayed > 15 min): 657,082 (19.71%)
- `scale_pos_weight` = 4.0723

---

## 3. Training Configuration

### Classification

| Setting | Value |
|---|---|
| Baseline | Logistic Regression (`class_weight='balanced'`, `saga`, `C=1.0`) |
| Primary Candidates | LightGBM Classifier (`scale_pos_weight=4.0723` vs `scale_pos_weight=1.0`) |
| Early-Stopping Metric | Validation AUC (`first_metric_only=True`, `stopping_rounds=50`) |
| LightGBM API | `eval_X` / `eval_y` (LightGBM 4.7.0 compliant, zero deprecation warnings) |
| `learning_rate` / `num_leaves` | 0.05 / 63 |
| `max n_estimators` | 1000 |
| `subsample` / `colsample_bytree` | 0.8 / 0.8 |
| Random seed | 42 |
| Threshold selection | Max F1 on validation, τ ∈ [0.20, 0.60] |
| LR training time | (loaded from cache) |
| LGB training time (weighted) | 0.9 min |
| LGB training time (unweighted) | 7.5 min |

### Regression

| Setting | Value |
|---|---|
| Baseline | Ridge Regression (`alpha=1.0`, `StandardScaler`) |
| Primary Candidates | LightGBM Regressor (`objective='huber'`, `alpha=0.9`) vs (`objective='regression_l1'`) |
| Early-Stopping Metric | Validation MAE / L1 (`first_metric_only=True`, `stopping_rounds=50`) |
| `learning_rate` / `num_leaves` | 0.05 / 63 |
| `max n_estimators` | 1000 |
| Random seed | 42 |
| Ridge training time | (loaded from cache) |
| LGB Huber training time | 2.0 min |
| LGB L1 training time | 0.6 min |

> [!NOTE]
> **LightGBM Huber 'alpha' parameter:** In LightGBM 4.x, `objective='huber'` uses `alpha` (a residual quantile, 0 < alpha < 1). With `alpha=0.9`, the top 10% of large residuals receive linear (MAE) treatment. This is **not** equivalent to a fixed 15-minute delta — the exact transition depends on the evolving residual distribution during training.

---

## 4. Classification Results

### 4.1 Majority-Class Baseline

| Metric | Value |
|---|---|
| Accuracy | 0.8465 |
| F1-Score | 0.0000 |

> [!WARNING]
> The naive baseline achieves 84.7% accuracy by always predicting "on-time" — proving accuracy alone is meaningless on this imbalanced dataset.

### 4.2 Logistic Regression Baseline

| Metric | Validation | Test |
|---|---|---|
| ROC-AUC | 0.6486 | 0.616 |
| PR-AUC | 0.2455 | 0.2363 |
| F1-Score | 0.3199 | 0.2985 |
| Precision | 0.2438 | 0.1882 |
| Recall | 0.465 | 0.7211 |
| Accuracy | 0.6965 | 0.4775 |
| Brier Score | 0.1996 | 0.361 |

### 4.3 LightGBM Classifier Candidate Comparison (Validation Set)

Early stopping monitored **validation AUC** with `first_metric_only=True` for both candidates.

| Candidate | Best Iteration | Val ROC-AUC | Val PR-AUC | Val Brier Score (Raw) | Default τ=0.50 F1 | Optimal τ* | Optimal τ* F1 (Prec / Rec) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Weighted** (`scale_pos_weight=4.07`) | 317 | 0.6588 | 0.2436 | 0.2280 | 0.3305 | τ=0.510 | 0.3307 (0.2293 / 0.5932) |
| **Unweighted** (`scale_pos_weight=1.0`) | 269 | 0.6573 | 0.2436 | 0.1300 | 0.0813 | τ=0.220 | 0.3288 (0.2289 / 0.5836) |

> [!NOTE]
> **Validation vs Test Brier Scores Clarification:** The Brier score of 0.1300 for the unweighted candidate was evaluated strictly on the **validation partition** ($N=966,109$). The raw Brier score of 0.2280 for the weighted model is inflated due to `scale_pos_weight=4.0723`. When analytical Bayes probability recalibration is applied, the weighted model's validation Brier score drops to **0.1282**, actually outperforming the unweighted candidate (0.1300).

**Selected Classifier Candidate:** **LightGBM (weighted (scale_pos_weight))**
**Selection Justification:** Comparable ROC-AUC (0.6588 vs 0.6573); weighted model achieved higher validation F1 (0.3307 vs 0.3288) with balanced recall (0.5932).

---

### 4.4 Threshold Selection (Validation Set)

Evaluated decision thresholds from τ = 0.20 to τ = 0.60 on the validation set.

| Threshold | F1 (Val) | Precision (Val) | Recall (Val) |
|---|---|---|---|
| τ = 0.50 (default) | 0.3305 | 0.2263 | 0.6120 |
| **τ = 0.510 (selected raw)** | **0.3307** | **0.2293** | **0.5932** |
| **τ_cal = 0.2036 (calibrated)** | **0.3307** | **0.2293** | **0.5932** |

---

### 4.5 Final Classification Results

#### Validation Set (Selected Model @ τ = 0.510 / τ_cal = 0.2036)

| Metric | Raw Score | Calibrated |
|---|---|---|
| ROC-AUC | 0.6588 | 0.6588 |
| PR-AUC | 0.2436 | 0.2436 |
| F1-Score | 0.3307 | 0.3307 |
| Precision | 0.2293 | 0.2293 |
| Recall | 0.5932 | 0.5932 |
| Accuracy | 0.6315 | 0.6315 |
| Brier Score | 0.2280 | **0.1282** |
| Mean Predicted Probability | 0.4585 | **0.1942** (True: 0.1535) |

#### Test Set — Final Honest Evaluation (@ τ = 0.510 / τ_cal = 0.2036)

| Metric | Raw Score | Calibrated |
|---|---|---|
| **ROC-AUC** | 0.6227 | 0.6227 |
| **PR-AUC** | 0.2202 | 0.2202 |
| **F1-Score** | 0.3012 | 0.3012 |
| Precision | 0.2128 | 0.2128 |
| Recall | 0.5152 | 0.5152 |
| Accuracy | 0.6315 | 0.6315 |
| Brier Score | 0.2282 | **0.1326** |
| Mean Predicted Probability | 0.4471 | **0.1892** (True: 0.1542) |

#### Confusion Matrix (Test Set @ τ = 0.510 / τ_cal = 0.2036)

| | Predicted On-time | Predicted Delayed |
|---|---:|---:|
| **Actual On-time** | 781,173 (TN) | 415,663 (FP) |
| **Actual Delayed** | 105,758 (FN) | 112,368 (TP) |

---

### 4.6 Probability Recalibration (Bayes Odds Correction)

#### Mathematical Derivation

When training LightGBM with `scale_pos_weight = w = 4.07233`, each delayed sample contributes $w$ times as much to the binary cross-entropy loss:
$$\mathcal{L} = -\sum_{i} \left[ w \cdot y_i \ln(p_i) + (1 - y_i) \ln(1 - p_i) \right]$$

This objective minimizes the risk under an artificial training population where positive prevalence is inflated by a factor of $w$. The resulting raw output logits $z_{\text{raw}} = \ln \left( \frac{p_{\text{raw}}}{1 - p_{\text{raw}}} \right)$ are shifted by an additive constant:
$$z_{\text{raw}} = z_{\text{true}} + \ln(w)$$

Applying Bayes' theorem to invert this prior shift yields the analytical calibrated probability:
$$p_{\text{cal}} = \frac{p_{\text{raw}}}{p_{\text{raw}} + w \cdot (1 - p_{\text{raw}})}$$

#### Mathematical Equivalence of Decision Thresholds

The optimal raw validation threshold $\tau_{\text{raw}} = 0.510$ transforms under the identical mapping:
$$\tau_{\text{cal}} = \frac{0.510}{0.510 + 4.07233 \times (1 - 0.510)} = \frac{0.510}{0.510 + 1.99544} = 0.203557 \approx 0.2036$$

Because the transformation $f(p) = \frac{p}{p + w(1-p)}$ has derivative $f'(p) = \frac{w}{[p + w(1-p)]^2} > 0$ for all $p \in (0, 1)$, it is strictly monotonically increasing. Consequently:
$$p_{\text{raw}} \ge \tau_{\text{raw}} \iff p_{\text{cal}} \ge \tau_{\text{cal}}$$

This guarantees **100% mathematical equivalence of binary decisions**:
- **Validation partition:** 0 mismatches out of 966,109 predictions (100.00% identical).
- **Test partition:** 0 mismatches out of 1,414,962 predictions (100.00% identical).

#### Production Serving Guidelines (Stage 2.5 API Contract)
1. **Model file intact:** `classifier_lgb.pkl` is preserved without retraining or modifying tree structures.
2. **Prediction pipeline:** The API inference helper `predict_lgbm_calibrated(...)` receives input features, evaluates `predict_proba(...)`, and returns calibrated probabilities.
3. **API response schema:** The public API field `delay_probability` outputs $p_{\text{cal}} \in [0.0, 1.0]$. The internal debugging field `raw_probability` logs $p_{\text{raw}}$ for audit tracking.
4. **Classification decision:** `is_delayed = (delay_probability >= 0.2036)` is identical to `(raw_probability >= 0.510)`.

---

## 5. Regression Results

### 5.1 Mean Predictor Baseline

| Metric | Value |
|---|---|
| Predicted value (always) | 2.03 min |
| MAE | 19.21 min |
| R² | 0.0000 (by definition) |

### 5.2 Ridge Regression Baseline

| Metric | Validation | Test |
|---|---|---|
| MAE | 18.68 min | 23.58 min |
| RMSE | 35.66 min | 40.12 min |
| Median AE | 12.01 min | 16.27 min |
| R² | 0.014 | -0.0911 |

### 5.3 LightGBM Regressor — Objective Comparison (Validation Set)

| Candidate Objective | Val MAE | Val RMSE | Val Median AE | Val R² |
|---|---|---|---|---|
| **Huber** (`alpha=0.9`) | 17.45 min | 35.76 min | 10.1 min | 0.0084 |
| **L1 / MAE** (`regression_l1`) | 17.1 min | 35.8 min | 9.46 min | 0.0058 |

**Selected Regressor Objective:** **LightGBM (regression_l1 (MAE))**
**Selection Justification:** L1 candidate achieved lower validation MAE (17.10 min vs 17.45 min) and lower median absolute error (9.46 min vs 10.10 min) with comparable RMSE.

---

### 5.4 Final Regression Results — Test Set

| Metric | Value |
|---|---|
| **MAE** | **17.81 min** |
| RMSE | 38.59 min |
| Median AE | 9.81 min |
| R² | -0.0094 |
| Mean true delay | 2.12 min |
| Mean predicted delay | -4.24 min |

#### Segment Analysis (Test Set — 4 Disjoint Partitions Covering 100%)

The 4 segments below form a mutually exclusive and collectively exhaustive partition of the entire test dataset ($N=1,414,962$):

| Segment | Delay Range | Sample Count (N) | Percentage | Segment MAE |
|---|---|---:|---:|---:|
| Early arrivals | Delay < 0 min | 914,542 | 64.63% | 9.41 min |
| FAA On-time | 0 ≤ Delay ≤ 15 min | 282,294 | 19.95% | 9.98 min |
| Moderate delays | 15 < Delay ≤ 60 min | 152,827 | 10.80% | 33.15 min |
| Severe delays | Delay > 60 min | 65,299 | 4.61% | 133.36 min |
| **Total Test Dataset** | **All Flights** | **1,414,962** | **100.00%** | **17.81 min** |

> [!NOTE]
> **Segment Interpretation:**
> - For **84.58% of flights** (early arrivals and on-time flights, $N=1,196,836$), the model's average error is under **10.0 minutes** (9.41 min and 9.98 min respectively).
> - For moderate delays (10.80% of flights), the average error is 33.15 minutes.
> - The remaining 4.61% of flights experience severe delays (> 60 min), where delays stretch up to 1,971 minutes. Predicting flight delays hours in advance based solely on pre-departure features cannot anticipate en-route ATC ground stops, mechanical turnarounds, or sudden thunderstorm fronts, leading to a high segment MAE of 133.36 min.

#### Mathematical Explanation of Negative Test R² (-0.0094)

The coefficient of determination $R^2$ is defined mathematically as:
$$R^2 = 1 - \frac{\text{SS}_{\text{res}}}{\text{SS}_{\text{tot}}} = 1 - \frac{\frac{1}{N}\sum_{i=1}^N (y_i - \hat{y}_i)^2}{\frac{1}{N}\sum_{i=1}^N (y_i - \bar{y})^2} = 1 - \frac{\text{MSE}}{\text{Var}(y)}$$

A negative $R^2$ value occurs when the model's Mean Squared Error (MSE) is strictly greater than the variance of the true target variable. While in ordinary least squares (OLS) regression $R^2 \ge 0$ is guaranteed on the training set, this guarantee does **not** hold out-of-sample or when training under non-squared loss functions. 

The negative test $R^2$ of $-0.0094$ is explained by three mathematical and domain factors:

1. **L1 Loss Optimizes the Conditional Median, Not the Conditional Mean:**
   The chosen model was trained with `objective='regression_l1'` to minimize Mean Absolute Error (MAE), because operational airline planners care about absolute minutes off schedule rather than squared minute penalties. Mathematically:
   $$\arg\min_{\hat{y}} \mathbb{E}[|Y - \hat{y}| \mid X] = \text{Median}(Y \mid X)$$
   By contrast, $R^2$ strictly evaluates deviations from the conditional mean $\mathbb{E}[Y \mid X]$.

2. **Severe Right-Skewness of Flight Delays:**
   Over 64.6% of flights arrive early ($y_i < 0$), with an empirical test median of approximately $-5.0$ minutes. However, the distribution has an extreme right tail extending to $+1,971$ minutes. This extreme positive skew pulls the test sample mean up to $\bar{y} = +2.12$ minutes, while the median remains negative. The L1 LightGBM model correctly outputs a mean prediction of $-4.24$ minutes, aligning with the conditional median.

3. **Asymmetric Squared Error Penalty on Tail Outliers:**
   Because $R^2$ squares errors, predictions far below an extreme positive outlier are punished quadratically. For a severe delay of $y = 1,000$ minutes:
   - The sample mean predictor ($\bar{y} = +2.12$) incurs squared error $(1000 - 2.12)^2 = 997.88^2 \approx 995,765$.
   - The median-seeking L1 model ($\hat{y} \approx -4.24$) incurs squared error $(1000 - (-4.24))^2 = 1004.24^2 \approx 1,008,498$.
   
   Summed across all 1,414,962 test observations:
   - $\text{MSE} = (38.59)^2 = 1,489.19$
   - $\text{Var}(y) = (38.41)^2 = 1,475.33$
   - $R^2 = 1 - \frac{1489.19}{1475.33} = 1 - 1.0094 = -0.0094$

4. **Operational Metric Superiority:**
   On the primary operational metric (MAE), LightGBM L1 achieves **17.81 minutes**, outperforming the mean baseline (19.21 min, an improvement of 1.40 min per flight across 1.41 million flights) and Ridge regression (23.58 min). On typical error (Median Absolute Error), LightGBM achieves **9.81 minutes**, compared to 16.27 minutes for Ridge. Evaluating an L1 median estimator using $R^2$ is an alignment mismatch between loss function and evaluation metric.

---

## 6. Feature Importance

See generated plots:
- `reports/figures/clf_feature_importance.png`
- `reports/figures/reg_feature_importance.png`

---

## 7. Limitations and Known Issues

1. **LightGBM Huber 'alpha' ≠ fixed 15-min delta:** `alpha=0.9` is a residual quantile, not a fixed minute threshold. The actual linear/quadratic transition depends on the residual distribution at each boosting round.
2. **Extreme delays underestimated:** Flights delayed 500+ minutes are rare in training data; the model will tend to underestimate them. RMSE is accordingly higher than MAE.
3. **October airport ID shift:** Some Oct 2015 test records use 5-digit DOT IDs. Historical features use Bayesian priors for unseen IDs, which handles this safely but introduces a minor domain shift.
4. **Q4 distribution shift:** Holiday traffic patterns in Oct–Dec differ from Jan–Jul training data, contributing to val/test metric gaps.
5. **Linear models inadequate:** Logistic and Ridge regressions underperform gradient boosted trees because delay dynamics involve non-linear interactions across origin congestion, route kinematics, and historical performance.
6. **Loss Function Alignment (L1 vs R²):** L1 regression models target the conditional median. On right-skewed aviation data, this produces small negative $R^2$ when evaluated against squared deviations from the sample mean, despite achieving superior MAE and MedAE.
7. **Probability Recalibration Requirement:** Raw probability outputs from models trained with `scale_pos_weight` are artificially inflated. The API serving layer must apply Bayes odds recalibration before returning `delay_probability` to downstream consumers.

---

## 8. Final Model Selection

| Task | Selected Model | Justification |
|---|---|---|
| Classification | LightGBM (weighted (scale_pos_weight)) | Comparable ROC-AUC (0.6588 vs 0.6573); weighted model achieved higher validation F1 (0.3307 vs 0.3288) with balanced recall (0.5932) |
| Regression | LightGBM (regression_l1 (MAE)) | L1 candidate achieved lower validation MAE (17.10 min vs 17.45 min) and lower median absolute error (9.46 min vs 10.10 min) with comparable RMSE. |

---

## 9. Saved Model Artifacts

| Artifact | Path |
|---|---|
| LightGBM Classifier | `saved_models/classifier_lgb.pkl` |
| Classifier Cat Encoders | `saved_models/classifier_lgb_cat_encoders.pkl` |
| Classifier Threshold | `saved_models/classifier_lgb_threshold.pkl` |
| Logistic Baseline | `saved_models/classifier_logistic.pkl` |
| LightGBM Regressor | `saved_models/regressor_lgb.pkl` |
| Regressor Cat Encoders | `saved_models/regressor_lgb_cat_encoders.pkl` |
| Ridge Baseline | `saved_models/regressor_ridge.pkl` |
| Model Metadata | `saved_models/model_metadata.json` |

## 10. Evaluation Figures

| Figure | Path |
|---|---|
| Confusion Matrix | `reports/figures/confusion_matrix.png` |
| ROC Curve | `reports/figures/roc_curve.png` |
| Precision-Recall Curve | `reports/figures/precision_recall_curve.png` |
| Threshold Scan | `reports/figures/threshold_scan.png` |
| Classifier Feature Importance | `reports/figures/clf_feature_importance.png` |
| Actual vs Predicted | `reports/figures/actual_vs_predicted.png` |
| Residual Distribution | `reports/figures/residual_distribution.png` |
| Residuals vs Predicted | `reports/figures/residuals_vs_predicted.png` |
| Regressor Feature Importance | `reports/figures/reg_feature_importance.png` |
