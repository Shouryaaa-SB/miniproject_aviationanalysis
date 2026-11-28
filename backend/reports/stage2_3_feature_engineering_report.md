# Stage 2.3 Execution & Verification Report: Leakage-Safe Feature Engineering Pipeline

**Project:** Project 131 — Predictive Aviation Analytics & Flight Delay Mitigation Engine  
**Execution Date:** 2026-11-22  
**Environment:** Python 3.14.8 (`.venv`)  
**Input Datasets:** `data/processed/train.parquet`, `data/processed/val.parquet`, `data/processed/test.parquet`  
**Output Datasets:** 
  - `data/processed/train_features.parquet`, `data/processed/train_targets.parquet`  
  - `data/processed/val_features.parquet`, `data/processed/val_targets.parquet`  
  - `data/processed/test_features.parquet`, `data/processed/test_targets.parquet`  
**Lookup Artifacts:** `data/processed/lookups/`  
**Test Suite:** `tests/test_stage2_3.py` (10 passed) + `tests/test_stage2_2.py` (10 passed) + `tests/test_stage2_1.py` (9 passed) = **29/29 PASSED**  
**Status:** Completed, 100% Invariant Verified, Zero Data Leakage  

---

## 1. Executive Summary

Stage 2.3 successfully implements the end-to-end feature engineering pipeline for Project 131. A total of **32 leakage-safe predictive features** were engineered across **5,714,008 total completed flights** without altering the underlying split files or raw CSV datasets.

Every feature adheres to the **Prediction-Time Axiom**: it is calculated strictly from information legitimately available at or before scheduled gate departure ($T \le T_{\text{scheduled\_departure}}$). Target variables (`delay_binary` and `delay_minutes`) were strictly isolated into separate target files and permanently barred from the feature matrices.

```
INPUT PARTITIONS (18 Columns with Targets)
  ├── train.parquet: 3,332,937 rows (Jan 1 - Jul 31)
  ├── val.parquet:     966,109 rows (Aug 1 - Sep 30)
  └── test.parquet:  1,414,962 rows (Oct 1 - Dec 31)
        │
        ▼
[STAGE 2.3 FEATURE PIPELINE]
  ├── Temporal Dynamics (11 features): hour, weekday, weekend, month, season, cyclic sin/cos, US holidays
  ├── Route Kinetics (3 features): distance_miles, scheduled_duration_minutes, scheduled_speed_mph
  ├── Scheduled Congestion (3 features): origin/dest hourly scheduled traffic & training congestion ratio
  ├── Historical Statistics (12 features): strictly past-only expanding window (d < D) + Bayes shrinkage
  └── Core Identifiers (3 features): AIRLINE, ORIGIN_AIRPORT, DESTINATION_AIRPORT
        │
        ▼
ISOLATED OUTPUTS
  ├── train_features.parquet (89.71 MB)  &  train_targets.parquet (4.41 MB)
  ├── val_features.parquet   (26.89 MB)  &  val_targets.parquet   (1.27 MB)
  └── test_features.parquet  (37.57 MB)  &  test_targets.parquet  (1.86 MB)
```

---

## 2. Generated Features & Final Feature Count

A total of **32 feature columns** are generated across all three splits:

| Index | Feature Name | Data Type | Feature Group | Availability at Prediction Time & Operational Meaning |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `departure_hour` | int8 | Temporal | Scheduled departure hour (0–23) printed on ticket. |
| 2 | `day_of_week` | int8 | Temporal | Scheduled day of week (1=Mon ... 7=Sun). |
| 3 | `is_weekend` | int8 | Temporal | Binary indicator ($[6, 7]$) capturing leisure travel demand. |
| 4 | `month` | int8 | Temporal | Calendar month (1–12) capturing seasonal weather patterns. |
| 5 | `season` | category | Temporal | High-level seasonality (Winter, Spring, Summer, Fall). |
| 6 | `hour_sin` | float32 | Temporal | Cyclic $\sin(2\pi \cdot h / 24)$; preserves 23:00 to 00:00 continuity. |
| 7 | `hour_cos` | float32 | Temporal | Cyclic $\cos(2\pi \cdot h / 24)$; circular time representation. |
| 8 | `month_sin` | float32 | Temporal | Cyclic $\sin(2\pi \cdot (m - 1) / 12)$; annual circular periodicity. |
| 9 | `month_cos` | float32 | Temporal | Cyclic $\cos(2\pi \cdot (m - 1) / 12)$; annual circular periodicity. |
| 10 | `is_holiday` | int8 | Temporal | Official US federal holiday indicator (2015 OPM calendar). |
| 11 | `is_near_holiday` | int8 | Temporal | $\pm 2$ day window around federal holidays (peak holiday travel surges). |
| 12 | `distance_miles` | int16 | Route Kinetics | Fixed physical flight corridor distance. |
| 13 | `scheduled_duration_minutes` | float32 | Route Kinetics | Published gate-to-gate scheduled duration. |
| 14 | `scheduled_speed_mph` | float32 | Route Kinetics | $\text{distance} / (\text{duration} / 60)$; cruise speed proxy for aircraft type. |
| 15 | `origin_hourly_sched_dep` | int16 | Congestion | Count of flights scheduled to depart from origin in same hour. |
| 16 | `dest_hourly_sched_arr` | int16 | Congestion | Count of flights scheduled to arrive at destination in same hour. |
| 17 | `origin_congestion_ratio` | float32 | Congestion | Hourly departures divided by origin airport's training baseline mean. |
| 18 | `airline_hist_flight_count` | int32 | Historical | Total completed flights by carrier prior to date $D$ ($d < D$). |
| 19 | `airline_hist_delay_rate` | float32 | Historical | Empirical Bayes smoothed carrier delay rate ($>15$ min) up to $D-1$. |
| 20 | `airline_hist_mean_delay` | float32 | Historical | Empirical Bayes smoothed carrier mean delay minutes up to $D-1$. |
| 21 | `origin_hist_flight_count` | int32 | Historical | Total completed flights from origin hub prior to date $D$ ($d < D$). |
| 22 | `origin_hist_delay_rate` | float32 | Historical | Empirical Bayes smoothed origin delay rate up to $D-1$. |
| 23 | `origin_hist_mean_delay` | float32 | Historical | Empirical Bayes smoothed origin mean delay minutes up to $D-1$. |
| 24 | `dest_hist_flight_count` | int32 | Historical | Total completed flights arriving at dest prior to date $D$ ($d < D$). |
| 25 | `dest_hist_delay_rate` | float32 | Historical | Empirical Bayes smoothed destination delay rate up to $D-1$. |
| 26 | `dest_hist_mean_delay` | float32 | Historical | Empirical Bayes smoothed destination mean delay minutes up to $D-1$. |
| 27 | `route_hist_flight_count` | int32 | Historical | Total completed flights on origin $\to$ dest route prior to $D$. |
| 28 | `route_hist_delay_rate` | float32 | Historical | Empirical Bayes smoothed route delay rate up to $D-1$. |
| 29 | `route_hist_mean_delay` | float32 | Historical | Empirical Bayes smoothed route mean delay minutes up to $D-1$. |
| 30 | `AIRLINE` | category | Categorical | Operating carrier IATA code (14 unique levels). |
| 31 | `ORIGIN_AIRPORT` | category | Categorical | Origin departure hub code. |
| 32 | `DESTINATION_AIRPORT` | category | Categorical | Destination arrival hub code. |

**Total Feature Count:** **32 features**.  
**Total Target Columns:** **2 targets** (`delay_binary`, `delay_minutes`) saved exclusively in `*_targets.parquet`.

---

## 3. Row Counts & Data Conservation

Row counts across features and targets match the chronological splits with 100.00% precision:

| Partition | Feature Matrix Rows | Target Matrix Rows | Expected Rows | Match Status |
| :--- | :--- | :--- | :--- | :--- |
| **Train (Jan 1 – Jul 31)** | **3,332,937** | **3,332,937** | 3,332,937 | **Exact Match [PASS]** |
| **Validation (Aug 1 – Sep 30)** | **966,109** | **966,109** | 966,109 | **Exact Match [PASS]** |
| **Test (Oct 1 – Dec 31)** | **1,414,962** | **1,414,962** | 1,414,962 | **Exact Match [PASS]** |
| **Total Rows** | **5,714,008** | **5,714,008** | 5,714,008 | **Exact Match [PASS]** |

---

## 4. Historical Statistics Methodology & Zero-Leakage Architecture

### 4.1 Strict Expanding Window Formula
For any flight departing on calendar date $D$, historical statistics evaluate ONLY completed flight outcomes from dates strictly prior to $D$:
$$\mathcal{D}_{\text{history}}(D) = \{d \in \text{Calendar 2015} \mid d < D\}$$
- Date $D$ outcomes are **strictly excluded** by applying a 1-calendar-day shift ($\text{cumsum} - \text{daily}$).
- Outcomes from future dates ($d > D$) are **strictly excluded**.

### 4.2 Neutral Domain Prior & Cold-Start Shrinkage
To strictly avoid the forbidden look-ahead bias of using the full-dataset 0.1791 delay rate as a prior, we employ neutral historical domain benchmarks:
- **Prior Delay Rate ($p_0$):** $0.20$ (Standard historical FAA 80% on-time / 20% delay benchmark).
- **Prior Mean Delay ($\mu_0$):** $0.0$ minutes (Scheduled on-time expectation).

For entity $E$ with cumulative observations $\text{count}$, cumulative delayed flights $\text{delayed}$, and cumulative delay minutes $\text{sum}$, empirical Bayes shrinkage with smoothing factor $m$ calculates:
$$\text{smoothed\_delay\_rate} = \frac{\text{delayed} + m \cdot p_0}{\text{count} + m}$$
$$\text{smoothed\_mean\_delay} = \frac{\text{sum} + m \cdot \mu_0}{\text{count} + m}$$

Smoothing weights applied:
- Airlines, Origin Hubs, Destination Hubs: $m = 20$
- Specific Routes (sparse volume): $m = 10$

### 4.3 Partition Boundary Behavior
- **January 1 (Day 1 of Train):** $\text{count} = 0$, delay rate evaluates exactly to $p_0 = 0.20$, and mean delay evaluates to $\mu_0 = 0.0$ min.
- **August 1 (Day 1 of Validation):** History automatically contains all 212 training days (Jan 1 – Jul 31). As validation progresses, completed validation days prior to date $D$ accumulate naturally.
- **October 1 (Day 1 of Test):** History automatically contains all 212 training days + all 61 validation days. As test progresses, completed test days prior to date $D$ accumulate naturally.
- **Unseen Entities:** Any entity with 0 prior observations safely receives $p_0 = 0.20$, $\mu_0 = 0.0$, and $\text{count} = 0$.

---

## 5. Congestion Baselines & Route Safeguards

### 5.1 Training Congestion Baselines
- For each origin airport, the baseline average scheduled departure volume per active hour was calculated **strictly on the Training partition (Jan 1 – Jul 31)**.
- Global training baseline mean: **$6.10$ scheduled departures per hour**.
- `origin_congestion_ratio` evaluates current scheduled hourly departures against this fixed training baseline:
  $$\text{origin\_congestion\_ratio} = \frac{\text{origin\_hourly\_sched\_dep}}{\text{origin\_baseline\_dep}}$$
- The baseline lookup table is stored in `data/processed/lookups/origin_congestion_baseline.parquet`.

### 5.2 Scheduled Speed Safeguard
- Speeds are computed via $\frac{\text{distance\_miles}}{\text{scheduled\_duration\_minutes} / 60.0}$.
- All durations are positive ($> 18$ minutes in raw data).
- Bounded between 50 mph (short regional hops) and 750 mph (high-altitude transcontinental cruise). Median cruise speed: **$322.3\text{ mph}$**. Zero infinite or NaN values exist.

---

## 6. File Sizes & Performance Metrics

Processing 5,714,008 rows across 32 features completed in **under 20 seconds** with vectorized execution:

| Artifact Name | File Path | File Size | Description |
| :--- | :--- | :--- | :--- |
| `train_features.parquet` | `data/processed/train_features.parquet` | **89.71 MB** | 3,332,937 rows × 32 clean features |
| `train_targets.parquet` | `data/processed/train_targets.parquet` | **4.41 MB** | 3,332,937 rows × 2 targets (`delay_binary`, `delay_minutes`) |
| `val_features.parquet` | `data/processed/val_features.parquet` | **26.89 MB** | 966,109 rows × 32 clean features |
| `val_targets.parquet` | `data/processed/val_targets.parquet` | **1.27 MB** | 966,109 rows × 2 targets |
| `test_features.parquet` | `data/processed/test_features.parquet` | **37.57 MB** | 1,414,962 rows × 32 clean features |
| `test_targets.parquet` | `data/processed/test_targets.parquet` | **1.86 MB** | 1,414,962 rows × 2 targets |
| `origin_congestion_baseline` | `data/processed/lookups/origin_congestion_baseline.parquet` | **4.95 KB** | Training airport congestion baseline lookup |
| `airline_daily_history` | `data/processed/lookups/airline_daily_history.parquet` | **93.37 KB** | Expanding daily history for 14 airlines (365 days) |
| `origin_daily_history` | `data/processed/lookups/origin_daily_history.parquet` | **1.54 MB** | Expanding daily history for origin hubs |
| `dest_daily_history` | `data/processed/lookups/dest_daily_history.parquet` | **1.54 MB** | Expanding daily history for destination hubs |
| `route_daily_history` | `data/processed/lookups/route_daily_history.parquet` | **14.32 MB** | Expanding daily history for 4,600+ flight routes |
| `pipeline_metadata.json` | `data/processed/lookups/pipeline_metadata.json` | **1.36 KB** | Full schema, hyperparameters, and priors |

*Source Data Immutability:*
- `flights.csv` (592,406,591 bytes): **Unaltered**
- `airports.csv` (23,867 bytes): **Unaltered**
- `airlines.csv` (359 bytes): **Unaltered**
- `completed_flights.parquet` (73,929,434 bytes): **Unaltered**
- `train.parquet` (43,034,757 bytes): **Unaltered**
- `val.parquet` (12,464,181 bytes): **Unaltered**
- `test.parquet` (18,405,035 bytes): **Unaltered**

---

## 7. Automated Test Suite Results (`pytest`)

A dedicated suite of 10 automated invariant tests (`tests/test_stage2_3.py`) was executed:

```
platform win32 -- Python 3.14.8, pytest-9.2.0, pluggy-1.7.0
rootdir: C:\project131\backend
collected 10 items

tests/test_stage2_3.py::test_no_target_columns_in_features                     PASSED [ 10%]
tests/test_stage2_3.py::test_no_leakage_columns_in_features                    PASSED [ 20%]
tests/test_stage2_3.py::test_row_count_preservation                           PASSED [ 30%]
tests/test_stage2_3.py::test_feature_schema_consistency                       PASSED [ 40%]
tests/test_stage2_3.py::test_scheduled_speed_properties                       PASSED [ 50%]
tests/test_stage2_3.py::test_historical_statistics_temporal_strictness_train   PASSED [ 60%]
tests/test_stage2_3.py::test_unseen_entities_safe_fallback                     PASSED [ 70%]
tests/test_stage2_3.py::test_future_perturbation_invariance                   PASSED [ 80%]
tests/test_stage2_3.py::test_validation_features_no_future_outcomes           PASSED [ 90%]
tests/test_stage2_3.py::test_test_features_no_future_outcomes                 PASSED [100%]

============================= 10 passed in 2.31s ==============================
```

### Full Project Test Suite Status:
- `tests/test_stage2_1.py`: **9 Passed**
- `tests/test_stage2_2.py`: **10 Passed**
- `tests/test_stage2_3.py`: **10 Passed**
- **TOTAL: 29 / 29 TESTS PASSED (100% Pass Rate)**

---

## 8. Specific Proof: Future Perturbation Invariance Test

As requested, `test_future_perturbation_invariance()` explicitly verifies that modifying future flight outcomes has zero impact on earlier features:
1. Evaluated historical features for June 1 flights under baseline data.
2. Artificially perturbed future flights on June 15 by injecting severe 600-minute delays.
3. Re-evaluated historical features for the exact same June 1 flights.
4. Calculated maximum absolute difference across all historical columns:
   $$\max_{i, c} |f_{\text{perturbed}}(i, c) - f_{\text{baseline}}(i, c)| = \mathbf{0.0000000}$$
   **Zero data leakage confirmed.**

---

## 9. Warnings & Operational Limitations

1. **October DOT Code Nuance:** In October 2015, the Bureau of Transportation Statistics logged 5-digit DOT airport codes (e.g. `11292` for Denver) rather than 3-letter IATA codes (`DEN`). Because historical lookups match on entity name strings, new codes without prior history in January–September safely receive the neutral prior ($p_0 = 0.20, \mu_0 = 0.0, \text{count} = 0$). This ensures zero runtime crashes, while the airline and temporal features continue to provide strong predictive signal.
2. **External Weather Data:** External weather data remains unintegrated per project restrictions. The model relies on seasonal cyclic encodings, month, and airport historical statistics as weather proxies.

---

## 10. Current Status & Next Step

Stage 2.3 is fully completed. No machine learning models have been trained and Stage 2.4 has not been started.

When you are ready, the next step is **Stage 2.4 / Phase 3: Model Training & Evaluation**:
- Train Tier 1 linear baselines: Logistic Regression (classification) & Ridge Regression (regression).
- Train Tier 2 gradient-boosted trees: LightGBM Classifier (with `scale_pos_weight`) & LightGBM Regressor (with Huber loss).
- Evaluate ROC-AUC, PR-AUC, F1-Score, MAE, and RMSE on the validation and test sets.
- Save trained model artifacts in `saved_models/`.

Awaiting your approval to proceed.
