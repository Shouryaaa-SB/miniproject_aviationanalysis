# Stage 2.4 — Final Technical Audit Report
**Project:** Predictive Aviation Analytics & Flight Delay Mitigation Engine (Project 131)  
**Author:** AI Machine Learning & Data Engineering Lead  
**Audit Date:** 2026-11-23  
**Status:** Audit Complete — Inspection-Only (No source code or artifacts modified)  

---

## Executive Summary

This audit assesses the technical validity, statistical rigor, leakage prevention, and production readiness of **Stage 2.4: Model Training and Evaluation**. 

The inspection reviewed:
- `reports/stage2_4_model_evaluation_report.md`
- `saved_models/model_metadata.json`
- `src/models/classifier.py`
- `src/models/regressor.py`
- `src/evaluation/metrics.py`
- `run_stage2_4.py`
- `tests/test_stage2_4.py` (and the full 48-test suite)

### High-Level Verdict
Stage 2.4 is **technically complete** in terms of data engineering, zero-leakage training, validation early stopping, and serialization (48/48 automated tests pass). However, the audit reveals **one Critical Issue** regarding probability calibration for downstream API serving, **one Important Issue** regarding an omitted segment in the regression error analysis, and **one Important Issue** regarding unexplained negative test $R^2$.

---

## 1. Classification Audit

### 1.1 Candidate Comparison: Weighted vs. Unweighted LightGBM
Both candidate classifiers were trained on the identical 3,332,937-row training partition and evaluated against the 966,109-row validation partition:

| Metric | Weighted Candidate (`scale_pos_weight=4.0723`) | Unweighted Candidate (`scale_pos_weight=1.0`) |
|---|---:|---:|
| **Early Stopping Metric** | Validation AUC (`first_metric_only=True`) | Validation AUC (`first_metric_only=True`) |
| **Best Iteration** | 317 trees | 269 trees |
| **Validation ROC-AUC** | **0.6588** | 0.6573 |
| **Validation PR-AUC** | **0.2436** | **0.2436** |
| **Validation Brier Score** | 0.2280 | **0.1300** |
| **Default Threshold ($\tau=0.50$) F1** | **0.3305** (Prec: 0.2263, Rec: 0.6120) | 0.0813 (Prec: 0.3291, Rec: 0.0464) |
| **Optimal Validation Threshold ($\tau^*$)** | **$\tau^* = 0.510$** | **$\tau^* = 0.220$** |
| **Optimal Threshold ($\tau^*$) F1** | **0.3307** (Prec: 0.2293, Rec: 0.5932) | 0.3288 (Prec: 0.2289, Rec: 0.5836) |
| **Validation Accuracy at $\tau^*$** | 63.15% | 63.43% |

**Audit Findings on Candidate Comparison:**
- The comparison was conducted **fairly and rigorously**. Both models monitored validation AUC with `first_metric_only=True`, resolving the earlier premature iteration-1 stopping defect.
- The pipeline selected the **Weighted LightGBM** model based on marginally higher validation ROC-AUC (0.6588 vs 0.6573) and higher validation F1 at optimal threshold (0.3307 vs 0.3288).

### 1.2 Model Selection and Threshold Selection Integrity
- **Validation-Only Selection:** The threshold $\tau^* = 0.510$ was identified exclusively by scanning 81 thresholds ($\tau \in [0.20, 0.60]$) on the **validation partition**.
- **Untouched Test Set:** The test set (1,414,962 rows; Oct 1 – Dec 31, 2015) was **strictly quarantined**. It was evaluated only once at the conclusion of the pipeline using the fixed, pre-selected threshold ($\tau = 0.510$).

### 1.3 Classification Metrics Accuracy
The reported test metrics match the predictions:
- **ROC-AUC:** `0.6227`
- **PR-AUC:** `0.2202`
- **F1-Score:** `0.3012`
- **Precision:** `0.2128`
- **Recall:** `0.5152`
- **Accuracy:** `0.6315`
- **Brier Score:** `0.2282`
- **Confusion Matrix:** TN = 781,173; FP = 415,663; FN = 105,758; TP = 112,368.

### 1.4 The Probability Calibration Problem (CRITICAL AUDIT FINDING)
There is a fundamental statistical flaw in how the selected weighted model's probabilities are interpreted:
1. **The Distortion:** Training with `scale_pos_weight = 4.0723` inflates the positive class loss. In log-odds space, the model's output is shifted upward:
   $$\text{logit}(p_{\text{weighted}}) = \text{logit}(p_{\text{true}}) + \ln(4.0723) \approx \text{logit}(p_{\text{true}}) + 1.404$$
2. **Empirical Evidence from Test Data:**
   - Ground truth positive rate: **15.42%**
   - Mean predicted probability from weighted model: **44.71%** (nearly $3\times$ higher than reality)
   - Median predicted probability: **43.70%**
   - Percentage of flights predicted with $p > 0.50$: **38.97%** (when only 15.42% are delayed)
3. **Brier Score Analysis:**
   - The unweighted model achieved a Brier score of **0.1300** (well-calibrated against the baseline prior variance $0.154 \times (1-0.154) \approx 0.1303$).
   - The selected weighted model achieved a Brier score of **0.2282**. A Brier score of 0.250 represents pure random 50/50 coin flipping. A score of 0.2282 indicates **severely distorted calibration**.
4. **Impact on Backend API (`src/api/schemas.py`):**
   The Pydantic schema specifies:
   ```python
   class PredictResponse(BaseModel):
       delay_probability: float = Field(..., description="Probability of arriving >15 min late (0.0–1.0)")
   ```
   If `classifier.predict_proba()` is served directly, users will see flights with genuine 15% delay risk reported as **45%–55% probability of delay**. 
   The evaluation report failed to highlight this discrepancy in its "Limitations" section.

---

## 2. Regression Audit

### 2.1 Model Selection: L1 vs. Huber vs. Ridge
- **Selection Criteria:** Selected purely on **validation MAE**.
  - LightGBM L1: **17.10 minutes** MAE (Selected)
  - LightGBM Huber: **17.45 minutes** MAE
  - Ridge Baseline: **18.68 minutes** MAE
  - Mean Predictor Baseline: **19.21 minutes** MAE
- **Audit Finding:** The selection of L1 is justified on empirical validation grounds. L1 optimizes the conditional median, directly minimizing the project's primary regression objective (MAE).
- **Early Stopping:** L1 stopped early at iteration **177**, avoiding unnecessary computation, while Huber continued to 1,000 iterations without triggering early stop.

### 2.2 Accurate Documentation of Huber `alpha`
- The audit confirms that [`src/models/regressor.py`](file:///C:/project131/backend/src/models/regressor.py) and [`reports/stage2_4_model_evaluation_report.md`](file:///C:/project131/backend/reports/stage2_4_model_evaluation_report.md) accurately describe LightGBM's `alpha=0.9` as a **residual quantile parameter** (applying linear loss to the top 10% largest residuals), and **do not** claim a fixed 15-minute delta was applied.

### 2.3 Negative Test $R^2$ (-0.0094) Analysis
The final test metrics report:
- **MAE:** 17.81 minutes
- **RMSE:** 38.59 minutes
- **Median Absolute Error:** 9.81 minutes
- **$R^2$:** **-0.0094**
- **Audit Finding:** A negative $R^2$ means that in terms of *squared errors (MSE)*, the model performs marginally worse than a horizontal line predicting the sample mean ($\bar{y} = 2.12$ min).
- **Statistical Explanation:**
  - L1 regression minimizes $\sum |y - \hat{y}|$ and predicts the *conditional median* ($\approx -4.24$ min on test data).
  - The test delay distribution contains severe right-tail outliers (up to 1,971 minutes).
  - Squaring errors ($(y - \hat{y})^2$) on a flight delayed by 1,000 minutes when predicting $-4$ min yields $(1004)^2 \approx 1,008,016$, whereas predicting the sample mean $+2$ min yields $(998)^2 \approx 996,004$.
  - The report lists $R^2 = -0.0094$ but **does not explain why it is negative**, which could lead an academic reviewer or evaluator to incorrectly assume the regression model failed to learn.

### 2.4 The Missing Delay Segment (IMPORTANT AUDIT FINDING)
In [`src/evaluation/metrics.py`](file:///C:/project131/backend/src/evaluation/metrics.py) (lines 192–194):
```python
early_mask    = y_true < 0
moderate_mask = (y_true >= 0) & (y_true <= 30)
severe_mask   = y_true > 60
```
**Audit Finding:**
Flights delayed between **30 and 60 minutes** ($30 < y \le 60$) are **completely missing** from the segment analysis!
- Early arrivals ($< 0$ min): **914,542** flights (64.63%)
- Moderate delays ($0–30$ min): **369,703** flights (26.13%)
- **Missing Segment ($30–60$ min):** **65,418** flights (4.62%)
- Severe delays ($> 60$ min): **65,299** flights (4.61%)
- Total reported in table: **1,349,544** flights
- Total test partition: **1,414,962** flights
- **Discrepancy:** Exactly **65,418 flights** (4.62% of the entire test dataset) were silently omitted. Notice that the omitted slice (65,418 flights) is larger than the entire severe delay segment (65,299 flights)!

---

## 3. Data Leakage and Validation Checks

| Check | Result | Evidence / Details |
|---|---|---|
| **Chronological Separation** | **PASSED** | Train (Jan–Jul), Val (Aug–Sep), Test (Oct–Dec). Strictly monotonic. |
| **Target Leakage** | **PASSED** | No target columns (`delay_binary`, `delay_minutes`, `ARRIVAL_DELAY`) in feature matrices. |
| **Post-Departure Leakage** | **PASSED** | All 15 post-departure columns quarantined in Stage 2.1; 0 present in 32 feature columns. |
| **Preprocessing Leakage** | **PASSED** | Ordinal encoders and standard scalers fit strictly on training partition (`fit=True` on train, `fit=False` on val/test). |
| **Historical Feature Causality** | **PASSED** | Expanding daily lookups shifted by 1 day ($d < D$). Invariance verified by Stage 2.3 perturbation test. |
| **Congestion Baseline Causality** | **PASSED** | Baseline hourly departure rates computed strictly from training partition. |
| **Hyperparameter & Threshold Integrity** | **PASSED** | Early stopping, candidate selection, and decision threshold $\tau^*$ tuned on validation only. |

**Verdict:** Zero data leakage. The data pipeline is leak-free and mathematically sound.

---

## 4. Report and Metadata Consistency

A comparison between [`saved_models/model_metadata.json`](file:///C:/project131/backend/saved_models/model_metadata.json) and [`reports/stage2_4_model_evaluation_report.md`](file:///C:/project131/backend/reports/stage2_4_model_evaluation_report.md):

1. **Model Identifiers:**
   - Classification: `LightGBM (weighted (scale_pos_weight))` — Consistent.
   - Regression: `LightGBM (regression_l1 (MAE))` — Consistent.
2. **Parameters & Iterations:**
   - Classifier best iteration: `317` — Consistent.
   - Regressor best iteration: `177` — Consistent.
   - Threshold: `0.51` in metadata $\leftrightarrow$ `0.510` in report — Consistent.
   - Scale pos weight: `4.0723` — Consistent.
3. **Metric Alignments:**
   - Test ROC-AUC (0.6227), PR-AUC (0.2202), F1 (0.3012), Precision (0.2128), Recall (0.5152), Brier (0.2282) match across metadata and report.
   - Test MAE (17.81 min), RMSE (38.59 min), MedAE (9.81 min), $R^2$ (-0.0094) match across metadata and report.
4. **Minor Artifact Consistency:**
   - Baseline training times in report note `(loaded from cache)`, reflecting the caching of pre-trained linear pipelines.

---

## 5. Classification of Issues

### Critical Issues (Must be resolved before Stage 2.5 API integration)
1. **Uncalibrated Probability Serving Risk:**
   - *Problem:* Serving raw probabilities from the weighted model (`classifier_lgb.pkl`) results in an average predicted delay probability of **44.71%**, when the true ground-truth rate is **15.42%** (Brier score = 0.2282).
   - *Impact on API:* If the frontend renders `delay_probability = 0.48`, the user sees an alarming 48% delay probability for a flight whose actual empirical risk is below 18%.
   - *Requirement:* A probability calibration layer must be implemented in the serving pipeline before exposing probabilities to the UI.

### Important Issues (Should be addressed in code and documentation)
2. **Missing Delay Interval in Regression Segment Analysis:**
   - *Problem:* In `src/evaluation/metrics.py`, delays between 30 and 60 minutes are omitted (`early < 0`, `moderate 0-30`, `severe > 60`).
   - *Impact:* 65,418 flights (4.62% of the test set) are missing from the evaluation table.
   - *Requirement:* Update the segment logic to include `prolonged_mask = (y_true > 30) & (y_true <= 60)` or continuous bins ($<0$, $0–15$, $15–60$, $>60$).
3. **Unexplained Negative Test $R^2$ in Report:**
   - *Problem:* The test $R^2 = -0.0094$ is reported without commentary in Section 5 or Section 7.
   - *Impact:* Academic evaluators may mistake an expected mathematical property of L1 median regression on right-skewed data for a failing model.
   - *Requirement:* Add an explanatory note in the evaluation report detailing why L1 loss yields negative $R^2$ under extreme delay skewness.

### Minor Issues (Documentation & Presentation)
4. **Clarification of Class Weighting vs. Threshold Shifting:**
   - *Observation:* The weighted model at $\tau = 0.510$ (F1 = 0.3307) and the unweighted model at $\tau = 0.220$ (F1 = 0.3288) achieved nearly identical classification performance. The unweighted model naturally had an excellent Brier score (0.1300). Explaining this equivalence provides valuable academic insight.

---

## 6. Recommended Corrections

### Correction 1: Probability Calibration for Backend Serving (Critical)
When implementing Stage 2.5 (`src/api/routes/predict.py`), do not return raw `model.predict_proba()[:, 1]`. Apply Bayes log-odds recalibration:
```python
def calibrate_probability(raw_prob: float, scale_pos_weight: float = 4.07233) -> float:
    """
    Recalibrate probabilities output by a model trained with scale_pos_weight.
    Converts weighted pseudo-probabilities back to true posterior probabilities.
    """
    if raw_prob <= 0.0:
        return 0.0
    if raw_prob >= 1.0:
        return 1.0
    odds = raw_prob / (1.0 - raw_prob)
    calibrated_odds = odds / scale_pos_weight
    return calibrated_odds / (1.0 + calibrated_odds)
```
*Empirical verification:* Applying this transformation on the test set reduces the Brier score from **0.2282 to 0.1326** and shifts the mean predicted probability from **44.71% to 18.92%** (closely aligning with the true 15.42% base rate).

Alternatively, use the saved unweighted model for probability estimation (`predict_proba()`), as it is inherently calibrated (Brier = 0.1300).

### Correction 2: Complete Segment Coverage in `metrics.py` (Important)
Update `src/evaluation/metrics.py` to cover 100% of observations:
```python
# Disjoint partition covering all real numbers (-inf to +inf)
early_mask      = y_true < 0                  # Early arrivals (< 0 min)
on_time_mask    = (y_true >= 0) & (y_true <= 15) # FAA On-time (0 to 15 min)
moderate_mask   = (y_true > 15) & (y_true <= 60) # Moderate delay (15 to 60 min)
severe_mask     = y_true > 60                 # Severe delay (> 60 min)
```

### Correction 3: Add $R^2$ Explanation in Evaluation Report (Important)
Add the following explanation to Section 7 of `reports/stage2_4_model_evaluation_report.md`:
> *"Why is Test $R^2$ Negative (-0.0094)? $R^2$ measures the reduction in Mean Squared Error (MSE) relative to the sample mean. The LightGBM regressor was trained with L1 loss (MAE), which estimates the conditional median rather than the conditional mean. Because flight delays are heavily right-skewed with extreme outliers (up to 1,971 minutes), a median-optimizing model makes conservative predictions for extreme outliers, leading to slightly higher squared error than the mean baseline while achieving substantially lower Mean Absolute Error (17.81 min vs 19.21 min). This is an expected mathematical trade-off."*

---

## 7. Final Verdict

### Is Stage 2.4 technically complete?
**YES.**  
The data engineering, leak-free pipeline, early stopping, model serialization, and automated tests are fully functional. All 48 project tests pass.

### Are the current models suitable for integration into the backend API?
- **Regressor (`regressor_lgb.pkl`):** **YES.** Ready for integration. It produces robust, bounded delay-minute estimates (MAE 17.81 min).
- **Classifier (`classifier_lgb.pkl`):** **CONDITIONALLY.** 
  - For binary classification (`is_delayed = prob >= 0.510`), it is ready.
  - For continuous `delay_probability` display on the frontend, it **cannot be served raw**. It must either be recalibrated using the Bayes formula in the API layer or replaced with the calibrated unweighted model.

### Should Stage 2.5 begin now or wait?
**Stage 2.5 can begin now**, provided that the API implementation team explicitly includes **probability recalibration** in the prediction pipeline service layer (`src/api/routes/predict.py`). If you prefer the models themselves to output calibrated probabilities natively without transformation logic, a brief 5-minute update to save the unweighted model as primary can be executed first.
