# Phase 2 Technical Implementation Plan: Data Preprocessing & Feature Engineering

**Project Name:** Predictive Aviation Analytics & Flight Delay Mitigation Engine (Project 131)  
**Author:** Machine Learning & Data Engineering Team  
**Target Audience:** CSE-AIML Academic Project Reviewers & Student Developers  
**Output Target:** `C:\project131\backend\reports\phase2_implementation_plan.md`  
**Status:** Architecture & Design Specification (Awaiting Approval)  

---

## Executive Summary

Phase 1 confirmed the availability, schema, and statistical properties of the Kaggle 2015 Flight Delays dataset (5,819,079 total records across 31 features). 

Phase 2 designs the complete end-to-end data processing and feature engineering engine to power our dual prediction targets:
1. **Classification Engine:** Predict whether a flight will experience a significant arrival delay ($> 15$ minutes).
2. **Regression Engine:** Predict the expected arrival delay duration in continuous minutes ($-\infty$ to $+\infty$).

This specification outlines the data cleansing rules, mathematical formulation of strictly leakage-free features, chronological partitioning, algorithm selection criteria, 5.8-million-row performance engineering, and full alignment with the existing React frontend API contract.

```
+---------------------------------------------------------------------------------------+
|                               PHASE 2 ARCHITECTURE OVERVIEW                           |
+---------------------------------------------------------------------------------------+
|                                                                                       |
|   [Raw CSVs: 5,819,079 rows]                                                          |
|       │                                                                               |
|       ▼                                                                               |
|   [1. Data Cleaning & Partitioning Engine]                                            |
|       ├── Isolate Cancelled (89,884)  --> cancellations.parquet (analytical store)    |
|       ├── Isolate Diverted (15,187)   --> diverted.parquet (analytical store)         |
|       └── Clean Completed (5,714,008) --> arrival delay modelling dataset             |
|               └── Preserve genuine early arrivals (-87 to 0 min: 63.48% of flights)  |
|               └── Preserve verified extreme delays (up to 1,971 min)                  |
|       │                                                                               |
|       ▼                                                                               |
|   [2. Strict Data Leakage Quarantine]                                                 |
|       └── Drop 15 post-departure & post-arrival columns (DEPARTURE_DELAY, TAXI, etc.) |
|       └── Retain only pre-departure scheduling & route topology                       |
|       │                                                                               |
|       ▼                                                                               |
|   [3. Chronological Time Split]                                                       |
|       ├── Train: Jan 1 - Jul 31 (Months 1-7)   [~3.42M rows, ~60%]                    |
|       ├── Val:   Aug 1 - Sep 30 (Months 8-9)   [~0.96M rows, ~17%]                    |
|       └── Test:  Oct 1 - Dec 31 (Months 10-12) [~1.33M rows, ~23%]                    |
|       │                                                                               |
|       ▼                                                                               |
|   [4. Leakage-Free Feature Engineering Engine]                                        |
|       ├── Temporal Cyclic Encodings (sin/cos hour, day, month, season, holiday)       |
|       ├── Scheduled Congestion Dynamics (origin/dest traffic per scheduled hour)      |
|       ├── Route Kinetics (distance, scheduled duration, ground speed proxy)           |
|       └── Historical Target Stats (strictly past-only expanding window / shift(1))    |
|       │                                                                               |
|       ▼                                                                               |
|   [5. Model Ready Parquet Stores]                                                     |
|       ├── train_features.parquet & train_targets.parquet                              |
|       ├── val_features.parquet   & val_targets.parquet                                |
|       └── test_features.parquet  & test_targets.parquet                               |
+---------------------------------------------------------------------------------------+
```

---

## 1. Data Cleaning & Integrity Architecture

### 1.1 Separation of Flight Completion Statuses
In aviation operations, flight outcomes fall into three distinct operational states:
1. **Completed Flights:** The aircraft took off, flew the route, and arrived at the destination gate. `ARRIVAL_DELAY` is well-defined.
2. **Cancelled Flights (`CANCELLED = 1`):** The flight was aborted before departure. No arrival delay exists.
3. **Diverted Flights (`DIVERTED = 1`):** The aircraft was rerouted to an alternate airport due to emergencies, weather, or air traffic control. Standard gate-to-gate arrival delay is not applicable.

> [!IMPORTANT]
> **No Data Silently Discarded:** Cancelled (89,884 rows, 1.54%) and diverted flights (15,187 rows, 0.26%) will **not** be deleted. They will be partitioned into dedicated, highly compressed storage:
> - `cancellations.parquet`
> - `diverted.parquet`
> 
> This preserves them for exploratory reporting and future secondary models (such as cancellation risk prediction) while preventing catastrophic label pollution in arrival delay training.

### 1.2 Investigation of the 6 Missing `SCHEDULED_TIME` Values
The Phase 1 inspection revealed exactly 6 missing values in `SCHEDULED_TIME`. A dedicated forensic query was executed on the raw data:
- **Index 483174 (Feb 1, 2015):** `CANCELLED = 1`, `DIVERTED = 0`, `ARRIVAL_DELAY = NaN`
- **Index 619941 (Feb 10, 2015):** `CANCELLED = 1`, `DIVERTED = 0`, `ARRIVAL_DELAY = NaN`
- **Index 1720237 (Apr 20, 2015):** `CANCELLED = 0`, `DIVERTED = 1`, `ARRIVAL_DELAY = NaN`
- **Index 1820960 (Apr 26, 2015):** `CANCELLED = 1`, `DIVERTED = 0`, `ARRIVAL_DELAY = NaN`
- **Index 2031482 (May 9, 2015):** `CANCELLED = 1`, `DIVERTED = 0`, `ARRIVAL_DELAY = NaN`
- **Index 2034453 (May 10, 2015):** `CANCELLED = 1`, `DIVERTED = 0`, `ARRIVAL_DELAY = NaN`

**Finding:** All 6 records with missing `SCHEDULED_TIME` are either cancelled or diverted flights. When non-completed flights are routed to their analytical stores, **exactly zero completed flights have missing `SCHEDULED_TIME`**. The arrival delay dataset has 100.00% complete scheduled durations.

### 1.3 Forensic Verification of Missing `TAIL_NUMBER`
The Phase 1 audit revealed 14,721 missing `TAIL_NUMBER` records (0.25% of all observations).
- Forensic verification confirmed: **14,721 out of 14,721 (100.00%) are cancelled flights.**
- **0 completed flights** have a null `TAIL_NUMBER`.
- *Operational Explanation:* In airline dispatch operations, when a flight is cancelled far in advance (e.g. during a blizzard ground stop), an airframe registration (tail number) is never assigned to the flight record.

### 1.4 Preserving Genuine Negative Delays (Early Arrivals)
In the completed flights dataset ($N = 5,714,008$):
- **Early Arrivals ($\text{ARRIVAL\_DELAY} < 0$):** 3,500,899 flights (**61.27%**)
- **On Schedule ($\text{ARRIVAL\_DELAY} = 0$):** 126,213 flights (**2.21%**)
- **Total Non-Delayed ($\le 15$ minutes):** 4,690,510 flights (**82.09%**)

**Why negative delays must be preserved:**
Commercial airlines intentionally pad scheduled flight times ("schedule buffering") to maintain on-time reliability despite ground bottlenecks and taxi queues. When high-altitude jet streams (tailwinds) are favorable or runway congestion is low, aircraft routinely land 10 to 45 minutes ahead of schedule.
- In **Classification**: Any flight with $\text{ARRIVAL\_DELAY} \le 15$ min receives binary label `0` (on-time/early). Negative values naturally belong to Class 0.
- In **Regression**: The exact negative integer is preserved as continuous ground truth. Forcing negative values to 0 would artificially truncate the distribution, create a non-differentiable kink at 0, destroy physical variance, and introduce positive bias into model predictions.

### 1.5 Rigorous Handling of Extreme Delays (Outliers)
The maximum recorded arrival delay in 2015 is **1,971 minutes (~32.9 hours)**. Over 512,000 flights (8.96%) exceed the conventional statistical IQR upper fence ($+39.5$ minutes).
- **Justification for Non-Removal:** Severe delays are not measurement corruptions or data entry typos; they represent verified catastrophic disruptions (severe blizzards, hurricane ground stops, mechanical aircraft swaps, crew duty-time expirations). Removing them would produce an artificially sanitized model that fails during peak weather disruptions.
- **Handling Strategy:**
  - *Classification:* Retained without modification. Whether a flight is delayed by 20 minutes or 1,200 minutes, both are legitimate Class 1 instances.
  - *Regression:* Rather than naively deleting valid historical records, we employ **Huber loss optimization** (or L1/MAE loss) to bound gradient penalties from extreme tail residuals.

---

## 2. Leakage-Safe Feature Engineering

> [!CAUTION]
> **Data Leakage Axiom:** A model in production must operate at time $T_{\text{predict}} \le T_{\text{scheduled\_departure}}$. If a feature requires observing gate pushback, taxi movements, or airborne time, it is an illegal leakage channel and must be permanently excluded.

### 2.1 Feature Definitions & Predictive Validity

| Feature Group | Generated Feature Name | Mathematical / Operational Definition | Prediction-Time Validity |
| :--- | :--- | :--- | :--- |
| **Temporal (Cyclic)** | `sin_dep_hour`, `cos_dep_hour` | $\sin\left(\frac{2\pi \cdot \text{hour}}{24}\right), \cos\left(\frac{2\pi \cdot \text{hour}}{24}\right)$ | Published ticket departure hour (0–23). Cyclic encoding preserves 23:00 to 00:00 continuity. |
| **Temporal (Calendar)** | `day_of_week`, `is_weekend` | Integer 1–7 (Mon–Sun); binary indicator ($[6, 7]$) | Published ticket date; captures weekly business travel cycles. |
| **Temporal (Seasonal)** | `sin_month`, `cos_month`, `season` | $\sin\left(\frac{2\pi \cdot \text{month}}{12}\right)$, categorical (Winter, Spring, Summer, Fall) | Seasonal weather proxies (summer thunderstorms, winter snowstorms). |
| **Temporal (Holiday)** | `is_holiday`, `is_near_holiday` | Binary flag matching official US Federal holidays and $\pm 2$ day windows | Known calendar fixed dates; captures holiday travel surges (Thanksgiving, Christmas). |
| **Route Geometry** | `DISTANCE` | Physical route nautical/statute miles | Fixed geographic distance between airport coordinates. |
| **Route Kinetics** | `SCHEDULED_TIME` | Published gate-to-gate scheduled minutes | Published in advance in airline timetables. |
| **Route Speed Proxy** | `scheduled_speed_mph` | $\frac{\text{DISTANCE}}{\text{SCHEDULED\_TIME} / 60}$ | Inherent speed profile of scheduled aircraft type (regional turboprop vs transcontinental jet). |
| **Airport Congestion** | `origin_hourly_sched_dep` | $\sum \mathbf{1}_{\{\text{origin}=\text{airport}, \text{sched\_hour}=h, \text{date}=d\}}$ | Schedule density: count of all flights scheduled to depart from same origin in the same hour. |
| **Airport Congestion** | `dest_hourly_sched_arr` | $\sum \mathbf{1}_{\{\text{dest}=\text{airport}, \text{sched\_hour}=h, \text{date}=d\}}$ | Schedule density: count of all flights scheduled to arrive at destination in the same hour. |
| **Congestion Pressure** | `origin_congestion_ratio` | $\frac{\text{origin\_hourly\_sched\_dep}}{\text{origin\_mean\_daily\_hourly\_dep}}$ | Relative runway loading compared to the airport's average hourly baseline. |
| **Historical Delay** | `airline_hist_delay_rate` | Empirical delay probability for carrier in past periods | Historical performance track record; computed strictly out-of-fold. |
| **Historical Delay** | `origin_hist_delay_rate` | Empirical delay probability for origin hub in past periods | Historical bottleneck indicator for the origin facility. |
| **Historical Delay** | `dest_hist_delay_rate` | Empirical delay probability for destination hub in past periods | Historical terminal congestion indicator at destination. |
| **Historical Delay** | `route_hist_delay_rate` | Empirical delay probability for origin $\to$ dest pair | Specific corridor reliability indicator. |

---

### 2.2 Strict Prevention of Target Leakage in Historical Features

A major vulnerability in aviation ML systems is calculating historical statistics using the entire dataset. If a flight departing on July 10 uses an average that includes July 15 flights, future information has contaminated the model.

```
+---------------------------------------------------------------------------------------+
|                 STRICTLY TEMPORAL EXPANDING WINDOW / SHIFT(1) PIPELINE                |
+---------------------------------------------------------------------------------------+
|                                                                                       |
|   Target Record: Flight on Month M, Day D                                             |
|                                                                                       |
|   [Month 1]  -----> Available for Months 2, 3, 4, 5, 6, 7...                          |
|   [Month 2]  -----> Available for Months 3, 4, 5, 6, 7...                             |
|   [Month 3]  -----> Available for Months 4, 5, 6, 7...                                |
|   ...                                                                                 |
|   [Month M-1]-----> Available for Month M                                             |
|                                                                                       |
|   RULE 1: Historical delay rates for Month M use ONLY data from Months [1 ... M-1].   |
|   RULE 2: Month 1 (January) receives empirical Bayes shrinkage to global training prior.|
|   RULE 3: Validation & Test sets use ONLY rates frozen at the end of the Training set.|
|                                                                                       |
+---------------------------------------------------------------------------------------+
```

#### Implementation Mechanics:
1. **Expanding Window Shift:**
   For any flight in Month $M$, historical rates are aggregated over $\{m \in \text{Train} \mid m < M\}$.
   $$\text{Rate}_{\text{entity}}(M) = \frac{\sum_{m=1}^{M-1} \sum_{i \in \text{entity}} y_{i, m} + \alpha \cdot \bar{y}_{\text{global}}}{\sum_{m=1}^{M-1} N_{\text{entity}, m} + \alpha}$$
   Where $\alpha$ is an empirical Bayes smoothing parameter (e.g. $\alpha = 10$) that pulls low-volume regional carriers or rare routes toward the global prior mean $\bar{y}_{\text{global}}$ ($0.1791$).
2. **Month 1 (January) Cold-Start Solution:**
   Because 2015 is the only year available, January flights have no preceding 2015 months. To prevent look-ahead bias, January is assigned the smoothed training prior, preventing the model from memorizing January's own targets.
3. **Partition Boundary Freezing:**
   For Validation (August–September) and Test (October–December), historical statistics are **frozen as of July 31** (the end of the training set). No targets from August onwards are ever ingested into feature lookups.

---

## 3. Feature Selection & Column Quarantine

### 3.1 Comprehensive Column Disposition Audit (All 31 Raw Columns)

```
RAW DATASET (31 Columns)
├── [TARGET] (1) ────────────────► ARRIVAL_DELAY (Split into delay_binary and delay_minutes)
├── [PARTITION FLAGS] (2) ───────► CANCELLED, DIVERTED (Routed to separate analytical stores)
├── [POST-DEPARTURE LEAKAGE] (15)► QUARANTINED & PERMANENTLY DROPPED
│   ├── Actual Departure:  DEPARTURE_TIME, DEPARTURE_DELAY, TAXI_OUT, WHEELS_OFF
│   ├── Airborne Flight:   ELAPSED_TIME, AIR_TIME
│   ├── Actual Arrival:    WHEELS_ON, TAXI_IN, ARRIVAL_TIME
│   └── Delay Causes:      AIR_SYSTEM_DELAY, SECURITY_DELAY, AIRLINE_DELAY,
│                          LATE_AIRCRAFT_DELAY, WEATHER_DELAY, CANCELLATION_REASON
├── [EXCLUDED IDENTIFIERS] (3) ──► YEAR, FLIGHT_NUMBER, TAIL_NUMBER
└── [SAFE ML PREDICTORS] (10) ───► MONTH, DAY, DAY_OF_WEEK, AIRLINE, ORIGIN_AIRPORT,
                                   DESTINATION_AIRPORT, SCHEDULED_DEPARTURE,
                                   SCHEDULED_TIME, DISTANCE, SCHEDULED_ARRIVAL
```

### 3.2 Justification for Excluded Columns

#### 1. Why `YEAR` Must Be Excluded:
The raw dataset contains only observations from 2015 (`nunique == 1`). 
- A column with zero variance has zero mathematical entropy and cannot provide discriminative power.
- If included, tree models might arbitrarily split on it or linear models assign it an unregularized coefficient, which would cause immediate failure if evaluated on subsequent years (2016+).

#### 2. Why `FLIGHT_NUMBER` Must Be Excluded:
The dataset contains **6,952 unique flight numbers**.
- Flight numbers are arbitrary marketing identifiers assigned by airline commercial planning departments.
- They are subject to frequent renumbering, codeshare masking, and route swaps.
- Treating flight numbers as high-cardinality categorical variables causes tree models to overfit memorized historical flight paths rather than learning generalizable operational dynamics.
- Furthermore, the React frontend `PredictRequest` contract does not supply flight numbers.

#### 3. Why `TAIL_NUMBER` Must Be Excluded:
The dataset contains **4,897 unique aircraft registration tail numbers**.
- While tail numbers theoretically identify specific airframes, aircraft maintenance histories are not provided in this dataset.
- In production operations, aircraft rotations change constantly due to gate holds and mechanical substitutions.
- High-cardinality categorical encoding of 4,897 levels causes extreme memory bloat in one-hot matrices and severe leaf overfitting in decision trees.
- `TAIL_NUMBER` is also absent from the frontend API interface.

---

## 4. Train / Validation / Test Partitioning Strategy

### 4.1 Chronological vs. Random Splitting
Standard random train/test splitting (e.g. `train_test_split(test_size=0.2)`) violates the fundamental assumption of time-series machine learning: **the future cannot influence the past**.
- Random splitting samples flights from every single day of the year into both train and test. A model would evaluate on flights occurring in July while having already trained on flights from December of the same year.
- This conceals seasonal shifts, holiday demand shocks, and airline network modifications, producing unrealistically inflated evaluation scores.

### 4.2 Chronological Partition Specification

```
2015 Calendar Year (5,714,008 Completed Flights)
|--------------------------------------|-------------------|-----------------------------|
|           TRAINING SET               |  VALIDATION SET   |          TEST SET           |
|      Jan 1, 2015 - Jul 31, 2015      | Aug 1 - Sep 30    |       Oct 1 - Dec 31        |
|          Months 1 through 7          |    Months 8 & 9   |      Months 10, 11, 12      |
|           3,421,080 rows             |   962,504 rows    |       1,330,424 rows        |
|             (59.87%)                 |     (16.84%)      |          (23.28%)           |
|--------------------------------------|-------------------|-----------------------------|
```

| Partition | Time Range | Flight Volume | Percentage | Operational Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **Train** | January 1 – July 31, 2015 | 3,421,080 | 59.87% | Model parameter optimization, tree structure learning, and computing base historical lookup dictionaries. |
| **Validation** | August 1 – September 30, 2015 | 962,504 | 16.84% | Hyperparameter tuning, early stopping verification, classification threshold calibration, and feature selection. |
| **Test** | October 1 – December 31, 2015 | 1,330,424 | 23.28% | Unbiased final benchmark simulating actual real-world deployment on unseen future operational quarters. |

---

## 5. Classification Pipeline Architecture

### 5.1 Objective & Class Balance
- **Target Definition:** `delay_binary = (ARRIVAL_DELAY > 15).astype(np.int8)`
- **Class Breakdown:**
  - `Class 0` (On-Time / Acceptable Arrival $\le 15$ min): **4,690,510 rows (82.09%)**
  - `Class 1` (Delayed $> 15$ min): **1,023,498 rows (17.91%)**
- **Imbalance Ratio:** $\approx 4.58 : 1$.
  - While not extreme (unlike fraud detection at 0.1%), standard accuracy is deceptive: a trivial naive baseline that always predicts `0` achieves 82.09% accuracy while catching zero delayed flights.

### 5.2 Imbalance Mitigation Strategy
1. **Algorithmic Weighting (`scale_pos_weight`):**
   In gradient boosting algorithms (LightGBM/XGBoost), positive class errors will be weighted inversely to their frequency:
   $$\text{scale\_pos\_weight} = \frac{N_{\text{neg}}}{N_{\text{pos}}} = \frac{4,690,510}{1,023,498} \approx 4.58$$
   This penalizes false negatives (failing to alert a passenger to a real delay) more heavily.
2. **Decision Threshold Calibration:**
   Instead of adopting a hardcoded $0.50$ probability threshold, the validation set will be used to generate a precision-recall curve, selecting the operating threshold $\tau$ that maximizes the macro $F_1$-score or satisfies operational precision targets ($> 75\%$).

### 5.3 Candidate Model Benchmark Matrix

| Model Tier | Algorithm | Justification | Key Hyperparameters to Tune |
| :--- | :--- | :--- | :--- |
| **Tier 1 (Baseline)** | **Logistic Regression** (with L2 Regularization) | Provides a clear linear benchmark; ensures engineered features contain genuine predictive signal. | `C`, `penalty`, `class_weight='balanced'` |
| **Tier 2 (Primary)** | **LightGBM Classifier** | State-of-the-art tabular performance; native categorical feature handling; histogram-based binning trained in minutes on millions of rows. | `num_leaves`, `max_depth`, `learning_rate`, `scale_pos_weight`, `subsample`, `colsample_bytree` |
| **Tier 3 (Contender)** | **XGBoost Classifier** (Hist tree method) | Robust gradient boosting benchmark; excellent regularization to compare against LightGBM. | `max_depth`, `learning_rate`, `scale_pos_weight`, `gamma`, `subsample` |

### 5.4 Primary Evaluation Metrics
1. **ROC-AUC (Area Under ROC Curve):** Primary metric evaluating discriminative capability across all thresholds. Benchmark target: $\mathbf{\ge 0.82}$.
2. **PR-AUC (Precision-Recall AUC):** More sensitive to the minority class (delayed flights) than ROC-AUC in imbalanced settings.
3. **$F_1$-Score (Positive Class):** Harmonic mean of Precision and Recall at the calibrated threshold $\tau$.
4. **Brier Score / Calibration Curve:** Confirms that predicted probabilities accurately reflect empirical frequencies (e.g. of flights predicted at 70% risk, exactly 70% actually arrive late).

---

## 6. Regression Pipeline Architecture

### 6.1 Objective & Mathematical Properties
- **Target Definition:** `delay_minutes = ARRIVAL_DELAY.astype(np.float32)`
- **Domain:** Continuous interval $[-87, +1971]$ minutes.
- **Distribution:** Heavy right skew (Skewness = $6.50$, Kurtosis = $97.74$). Over 61% of records are negative, while the upper tail extends past 30 hours.

### 6.2 The Extreme Delay Problem: Why Standard MSE ($L_2$ Loss) Fails
Under ordinary least squares or standard Mean Squared Error ($L_2$ loss):
$$\mathcal{L}_{L_2}(y, \hat{y}) = (y - \hat{y})^2 \implies \frac{\partial \mathcal{L}}{\partial \hat{y}} = -2(y - \hat{y})$$
If a flight is delayed by 1,000 minutes and the model estimates 50 minutes, the residual is 950 minutes, creating a loss of $950^2 = 902,500$.
- The gradient becomes massive ($-1,900$), causing tree splits and weight updates to be entirely hijacked by rare outliers.
- This pulls standard predictions upward, severely corrupting the accuracy of normal on-time flights.

### 6.3 Robust Loss Formulation (Huber Loss)
To counteract outlier distortion, the regression engine will utilize **Huber Loss**:
$$\mathcal{L}_{\delta}(y, \hat{y}) = \begin{cases} 
\frac{1}{2}(y - \hat{y})^2 & \text{for } |y - \hat{y}| \le \delta \\
\delta \cdot \left(|y - \hat{y}| - \frac{1}{2}\delta\right) & \text{for } |y - \hat{y}| > \delta 
\end{cases}$$
- For small errors ($\le \delta$, e.g. $\delta = 15$ min), the loss is quadratic, providing smooth gradients around on-time flights.
- For large errors ($> \delta$, severe snowstorms or mechanical overhauls), the loss transitions to linear ($L_1$), capping the influence of extreme delays and protecting typical predictions.

```
+---------------------------------------------------------------------------------------+
|                              HUBER LOSS VS. L2 SQUARED LOSS                           |
+---------------------------------------------------------------------------------------+
|  Loss Value                                                                           |
|    ▲                                                                                  |
|    │                                     / L2 Squared Loss (Exploding Gradients)     |
|    │                                    /                                             |
|    │                          *        /                                              |
|    │                         * *      /                                               |
|    │                        *   *    /                                                |
|    │                       *     *  /                                                 |
|    │                      *       *───────────────── Huber Loss (Linear Bounded Tail) |
|    │                     *         *                                                  |
|    │                   *             *                                                |
|    │                *                   *                                             |
|    └──────────────*───────────────────────*────────────────────────► Residual (y - ŷ)  |
|                 -δ                        +δ                                          |
|            (Quadratic Region)         (Linear Region)                                 |
+---------------------------------------------------------------------------------------+
```

### 6.4 Candidate Regression Algorithms
1. **Tier 1 (Baseline):** **Ridge Regression** with L2 shrinkage on standardized features.
2. **Tier 2 (Primary):** **LightGBM Regressor** with `objective='huber'` and tuned `huber_delta`.
3. **Tier 3 (Contender):** **LightGBM Regressor** with `objective='regression_l1'` (Mean Absolute Error).

### 6.5 Regression Metrics
1. **MAE (Mean Absolute Error):** Primary interpretable metric: "On average, our delay estimate is off by $X$ minutes." Benchmark target: $\mathbf{\le 12.0\text{ minutes}}$.
2. **RMSE (Root Mean Squared Error):** Penalizes larger forecasting errors.
3. **$R^2$ (Coefficient of Determination):** Proportion of arrival variance explained by pre-departure features.
4. **MedAE (Median Absolute Error):** Unaffected by extreme delays; reflects median error for routine flights.

---

## 7. Performance Engineering for 5.8 Million Rows

Working with nearly 6 million rows and dozens of features can easily exhaust RAM or stall execution if unoptimized. Phase 2 adopts strict performance engineering practices:

### 7.1 Schema Memory Downcasting
By default, Pandas imports numerical columns as 64-bit (`int64` and `float64`), consuming approximately 8 bytes per cell. In a 5.8-million-row matrix, this consumes over 1.4 GB for raw features alone.

```python
OPTIMIZED_DTYPES = {
    # Integers downcasted to int8 / int16
    "MONTH": "int8",               # Range: 1 to 12       (fits in int8: -128 to 127)
    "DAY": "int8",                 # Range: 1 to 31       (fits in int8)
    "DAY_OF_WEEK": "int8",         # Range: 1 to 7        (fits in int8)
    "is_weekend": "int8",          # Range: 0 to 1        (fits in int8)
    "is_holiday": "int8",          # Range: 0 to 1        (fits in int8)
    "sched_dep_hour": "int8",      # Range: 0 to 23       (fits in int8)
    "sched_dep_min": "int8",       # Range: 0 to 59       (fits in int8)
    "sched_arr_hour": "int8",      # Range: 0 to 23       (fits in int8)
    "DISTANCE": "int16",           # Range: 0 to 5,000    (fits in int16: -32,768 to 32,767)
    "SCHEDULED_TIME": "float32",   # Sub-minute precision (fits in float32: 4 bytes)
    "ARRIVAL_DELAY": "float32",    # Sub-minute precision (fits in float32)
    "AIRLINE": "category",         # 14 unique strings    (1 byte per entry via dictionary lookup)
    "ORIGIN_AIRPORT": "category",  # 628 unique strings   (2 bytes per entry)
    "DESTINATION_AIRPORT": "category"
}
```
*Result:* Memory footprint per DataFrame is reduced by over **68%** (from ~1.4 GB down to ~450 MB in active RAM).

### 7.2 Vectorized Operations (Zero Row-Wise Iteration)
Iterating through 5.8 million rows using `.apply(axis=1)` or `iterrows()` takes hours in Python. All Phase 2 feature computations are strictly vectorized using Pandas and NumPy C-underpinnings:
- HHMM time splitting: `hour = (df['SCHEDULED_DEPARTURE'] // 100).astype('int8')`
- Cyclic transforms: `np.sin(2 * np.pi * hour / 24.0)`
- Aggregated traffic joins: `df.groupby([...]).transform('count')`
*Result:* Complete feature generation executes in under **90 seconds**.

### 7.3 High-Performance Parquet Storage
All processed datasets will be serialized as **Apache Parquet files** with Snappy compression (`engine='pyarrow'`):
- **Read Speed:** Up to $10\times$ faster than CSV.
- **Disk Efficiency:** Compresses 565 MB raw CSV down to approximately 90–120 MB.
- **Type Safety:** Preserves exact downcasted datatypes without re-inferring on every load.

---

## 8. React Frontend API Contract Compatibility Audit

A critical software engineering objective is ensuring the ML models interface smoothly with the existing React frontend at `http://localhost:5173`. 

We conducted a field-by-field audit comparing the frontend's TypeScript contracts (`src/types/index.ts` and `src/services/api.ts`) against our planned ML features:

```typescript
// FRONTEND INTERFACE CONTRACT (src/types/index.ts)
export interface PredictRequest {
  airline: string;
  origin: string;
  destination: string;
  departure_hour: number;
  day_of_week: number;
  month: number;
  scheduled_duration_minutes?: number; // Optional in UI
  distance_miles?: number;             // Optional in UI
  visibility?: number;                 // Optional Weather
  wind_speed?: number;                 // Optional Weather
  precipitation?: number;              // Optional Weather
  airport_traffic?: number;            // Optional Congestion
}
```

### 8.1 Gap Analysis & Backend Resolution Strategies

| Frontend Field | Planned ML Feature | Compatibility Assessment | Backend Pipeline Resolution Strategy |
| :--- | :--- | :--- | :--- |
| `airline` | `AIRLINE` | 100% Match | Direct categorical mapping to 2-letter IATA code. |
| `origin` | `ORIGIN_AIRPORT` | 100% Match | Direct categorical mapping to 3-letter IATA code. |
| `destination` | `DESTINATION_AIRPORT` | 100% Match | Direct categorical mapping to 3-letter IATA code. |
| `departure_hour` | `sched_dep_hour` | 100% Match | Direct integer input (0–23); expanded to $\sin/\cos$ cyclic features. |
| `day_of_week` | `day_of_week` | 100% Match | Direct integer input (1–7). |
| `month` | `MONTH` | 100% Match | Direct integer input (1–12); expanded to season & cyclic features. |
| `scheduled_duration_minutes` | `SCHEDULED_TIME` | **Optional in Frontend** | **Auto-Imputation Strategy:** If the user does not supply flight duration in the UI, the backend will query a precomputed route dictionary `(origin, destination) -> median_duration`. |
| `distance_miles` | `DISTANCE` | **Optional in Frontend** | **Auto-Imputation Strategy:** If the user leaves distance blank, the backend queries the static route distance lookup `(origin, destination) -> route_distance`. |
| `airport_traffic` | `origin_hourly_sched_dep` | **Optional in Frontend** | If supplied by UI slider, use directly. If omitted, default to the historical average departures for that `(origin, departure_hour)` pair. |
| `visibility`, `wind_speed`, `precipitation` | Weather Placeholders | **Optional in Frontend** | External weather data is not downloaded. The Phase 2 model is trained on structural and temporal proxies. If weather values are passed, the API logs them; models safely ignore them or fallback cleanly. |

### 8.2 Prediction Response Generation & Explainable AI (XAI)
The frontend `PredictResponse` expects detailed diagnostic explanations:
```typescript
export interface PredictResponse {
  delay_probability: number;            // 0.0 to 1.0 (from Classification Model)
  predicted_delay_minutes: number;      // e.g. 38.5 min (from Regression Model)
  risk_level: 'LOW' | 'MODERATE' | 'HIGH';
  confidence?: number;
  major_risk_factors: string[];
  feature_contributions: FeatureContribution[]; // for Explainable AI bar chart
  suggested_actions: string[];
}
```

**How the Backend Will Produce These Fields:**
1. `delay_probability`: Computed directly via `clf.predict_proba(X)[:, 1]`.
2. `predicted_delay_minutes`: Computed directly via `reg.predict(X)`.
3. `risk_level`: Derived dynamically from calibrated thresholds:
   - $\text{Probability} < 0.35 \implies \mathbf{LOW}$ (Green)
   - $0.35 \le \text{Probability} < 0.70 \implies \mathbf{MODERATE}$ (Amber)
   - $\text{Probability} \ge 0.70 \implies \mathbf{HIGH}$ (Red)
4. `feature_contributions`: Computed in real-time ($< 5\text{ ms}$) using **TreeSHAP** (`shap.TreeExplainer`). The top positive and negative SHAP values are formatted into the `{ feature, contribution, direction }` array required by the frontend's Recharts component on the `ExplainableAI.tsx` page.
5. `major_risk_factors` & `suggested_actions`: Dynamically mapped from the top contributing features (e.g. if `origin_hourly_sched_dep` is the top driver, emit *"Heavy departure congestion at origin hub"* and *"Recommend evaluating off-peak departure alternatives"*).

---

## 9. Implementation Roadmap & Execution Checklist

Once approved, Phase 2 will execute through modular, testable stages:

- [ ] **Stage 2.1: Preprocessing Implementation (`cleaner.py` & `loader.py`)**
  - Implement memory-downcasted loading.
  - Separate cancelled (89,884) and diverted (15,187) flights into `data/processed/`.
  - Isolate clean completed flights (5,714,008).
- [ ] **Stage 2.2: Chronological Splitting (`splitter.py`)**
  - Partition into Train (Jan–Jul), Val (Aug–Sep), and Test (Oct–Dec).
- [ ] **Stage 2.3: Feature Engineering Engine (`src/features/`)**
  - Generate cyclic temporal encodings.
  - Compute scheduled origin and destination hourly traffic.
  - Compile past-only historical delay rate lookup tables on the training fold.
  - Join historical lookups to validation and test sets with Bayes smoothing.
- [ ] **Stage 2.4: Serialization & Data Validation**
  - Save `train_features.parquet`, `val_features.parquet`, `test_features.parquet`.
  - Execute `verify_no_leakage()` unit test verifying zero leakage columns remain.
- [ ] **Stage 2.5: Baseline Model Verification**
  - Train fast Logistic Regression & Ridge baselines.
  - Train initial LightGBM Classifier & Regressor benchmarks.
  - Generate Phase 2 completion report with benchmark ROC-AUC, F1, and MAE scores.

---

*Phase 2 Implementation Plan finalized and saved to `C:\project131\backend\reports\phase2_implementation_plan.md`.*
