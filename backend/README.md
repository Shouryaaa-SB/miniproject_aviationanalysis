# FlightSense — Backend ML Pipeline & FastAPI Service

> **Predict Smarter. Fly Better.**

**Live Frontend URL:** https://miniproject-aviationanalysis-frontend.onrender.com/

Backend inference engine, feature synthesis layer, model training scripts, and REST API for **FlightSense** — the **AI-Powered Aviation Intelligence Platform** that predicts flight delays, analyzes airport congestion, provides explainable AI insights, and supports aviation operational decisions.

---

## 1. Backend Architecture & Directory Structure

The backend enforces strict separation between offline ETL/training pipelines (`src/preprocessing/`, `src/features/`, `src/models/`, `src/evaluation/`) and the online REST inference server (`src/api/`, `main.py`).

```
C:\project131\backend\
├── main.py                              # FastAPI entrypoint, CORS middleware & startup lifespan
├── requirements.txt                     # Reconciled Python dependencies (includes tabulate)
├── inspect_data.py                      # Stage 1 raw CSV schema & leakage inspection runner
├── run_stage2_1.py                      # Stage 2.1 cleaner & status partitioning runner
├── run_stage2_2.py                      # Stage 2.2 chronological split runner
├── run_stage2_3.py                      # Stage 2.3 feature engineering pipeline runner
├── run_stage2_4.py                      # Stage 2.4 training, candidate selection & evaluation runner
│
├── src\
│   ├── preprocessing\
│   │   ├── loader.py                    # Memory-downcast raw CSV loader
│   │   ├── leakage_guard.py             # Quarantines 15 post-departure columns
│   │   ├── cleaner.py                   # Status partitioning & dual target creation
│   │   └── splitter.py                  # Strict chronological split (Jan-Jul / Aug-Sep / Oct-Dec)
│   ├── features\
│   │   ├── temporal.py                  # Cyclic time transforms, season & 2015 OPM holidays
│   │   ├── route.py                     # Distance, scheduled duration & bounded cruise speed
│   │   ├── traffic.py                   # Scheduled hourly departure/arrival congestion
│   │   ├── historical.py                # Expanding 1-day-lag empirical Bayes statistics
│   │   ├── weather.py                   # Phase 2 NOAA placeholder (WEATHER_AVAILABLE=False)
│   │   └── pipeline.py                  # Master 32-feature FEATURE_COLUMNS orchestrator
│   ├── models\
│   │   ├── classifier.py                # LightGBM & Logistic classifiers + Bayes recalibration
│   │   └── regressor.py                 # LightGBM (L1/Huber) & Ridge regressors
│   ├── evaluation\
│   │   ├── metrics.py                   # Classification, 4-segment regression & baseline metrics
│   │   └── plots.py                     # Evaluation figures generator (saved to reports/figures/)
│   └── api\
│       ├── dependencies.py              # ModelManager singleton loaded once at startup
│       ├── schemas.py                   # Pydantic v2 models matching React TypeScript contracts
│       ├── routes\
│       │   ├── __init__.py              # Master /api/v1 router aggregator
│       │   ├── health.py                # GET  /api/v1/health
│       │   ├── predict.py               # POST /api/v1/predict
│       │   ├── dashboard.py             # GET  /api/v1/dashboard/overview
│       │   ├── flights.py               # GET  /api/v1/flights
│       │   ├── congestion.py            # GET  /api/v1/airports/congestion
│       │   ├── weather.py               # GET  /api/v1/weather
│       │   └── reports.py               # GET  /api/v1/reports
│       └── services\
│           ├── prediction_service.py    # 32-feature synthesis, Bayes calibration, TreeSHAP
│           └── data_service.py          # Pre-scored 5K cache, IATA/DOT resolution, aggregates
│
├── saved_models\                        # Frozen trained artifacts (DO NOT retrain in serving)
│   ├── classifier_lgb.pkl               # Weighted LightGBM classifier (317 trees, spw=4.0723)
│   ├── classifier_lgb_cat_encoders.pkl  # Training OrdinalEncoders for categoricals
│   ├── classifier_lgb_threshold.pkl     # Optimal validation raw threshold (0.51)
│   ├── regressor_lgb.pkl                # L1 LightGBM regressor (177 trees)
│   ├── regressor_lgb_cat_encoders.pkl   # Training OrdinalEncoders for categoricals
│   ├── classifier_logistic.pkl          # Logistic Regression baseline
│   ├── regressor_ridge.pkl              # Ridge Regression baseline
│   └── model_metadata.json              # Canonical hyperparameters, schemas & metrics
│
├── data\
│   ├── raw\                             # flights.csv (5.82M rows), airports.csv, airlines.csv
│   └── processed\
│       ├── completed_flights.parquet    # 5,714,008 completed flights
│       ├── cancellations.parquet        # 89,884 cancelled flights
│       ├── diverted.parquet             # 15,187 diverted flights
│       ├── train.parquet / val.parquet / test.parquet
│       ├── *_features.parquet / *_targets.parquet
│       └── lookups\                     # Frozen train-boundary & routing lookup tables
│           ├── airline_latest_train.parquet
│           ├── origin_latest_train.parquet
│           ├── dest_latest_train.parquet
│           ├── route_latest_train.parquet
│           ├── origin_congestion_baseline.parquet
│           ├── route_geometry.parquet
│           ├── dot_to_iata.json         # 307 mapped October 2015 DOT airport IDs
│           ├── cached_flights_5k.parquet# 5,000 stratified test flights scored by LightGBM
│           └── pipeline_metadata.json
│
├── reports\                             # Stage 1–3 audit reports & figures/
├── tests\                               # 77 automated pytest assertions across Stages 2.1–2.6
└── scratch\                             # 57 historical dev/verification scripts (not imported)
```

---

## 2. Environment Setup & Dependency Installation

### Prerequisites
- **Python:** 3.10–3.14 (verified on **Python 3.14.8** inside `backend/.venv`)
- **Dataset:** Kaggle 2015 U.S. DOT Flight Delays (`flights.csv`, `airports.csv`, `airlines.csv`) placed in `data/raw/`. Pre-computed `.pkl` models and `.parquet` lookups are already stored in `saved_models/` and `data/processed/lookups/`.

### Installation
```powershell
cd C:\project131\backend

# Option 1: Activate existing virtual environment
.\.venv\Scripts\Activate.ps1

# Option 2: Create a clean virtual environment and install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Start the Development API Server
```powershell
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`
- Health Probe: `http://127.0.0.1:8000/api/v1/health`

---

## 3. Startup Model Loading (`ModelManager` Singleton)

On application startup, FastAPI executes the `lifespan` context manager in `main.py`, calling `get_model_manager()` in `src/api/dependencies.py`.

`ModelManager.load_all()` performs one-time initialization into RAM (measured `~78–86 ms` startup load; `~230 MB` RSS process footprint):
1. Loads `classifier_lgb.pkl`, `classifier_lgb_cat_encoders.pkl`, and `classifier_lgb_threshold.pkl` (`0.510`).
2. Loads `regressor_lgb.pkl` and `regressor_lgb_cat_encoders.pkl`.
3. Reads `saved_models/model_metadata.json` for `scale_pos_weight` (`4.0723303940756255`) and `calibrated_threshold` (`0.203557`).
4. Loads `airlines.csv` (14 carriers) and `airports.csv` (322 airports) reference maps.
5. Loads frozen schedule & historical lookups (`origin_congestion_baseline.parquet`, `pipeline_metadata.json`, `route_geometry.parquet`, `airline_latest_train.parquet`, `origin_latest_train.parquet`, `dest_latest_train.parquet`, `route_latest_train.parquet`).
6. Loads `dot_to_iata.json` (307 DOT numeric ID $\leftrightarrow$ IATA code mappings) to construct bidirectional dictionaries (`dot_to_iata` and `iata_to_dot`).

`DataService` lazily caches `data/processed/lookups/cached_flights_5k.parquet` (164.9 KB, `~4.2 ms` read time) so `GET /api/v1/flights` and `/api/v1/reports` avoid loading the full `1,414,962`-row `test.parquet` file.

---

## 4. 32-Feature Prediction Pipeline (`PredictionService`)

`PredictionService.build_feature_dataframe()` converts incoming `PredictRequest` payloads into a 1-row `pandas.DataFrame` whose columns and NumPy/Categorical dtypes match `FEATURE_COLUMNS` in `src/features/pipeline.py` identically (`32 / 32` exact match):

| Group | Count | Feature Names | Live Inference Synthesis & Fallbacks |
|:---|---:|:---|:---|
| **Temporal** | 11 | `departure_hour` (`int8`), `day_of_week` (`int8`), `is_weekend` (`int8`), `month` (`int8`), `season` (`category`), `hour_sin`, `hour_cos`, `month_sin`, `month_cos` (`float32`), `is_holiday`, `is_near_holiday` (`int8`) | Cyclic sine/cosine encodings; `season` via `SEASON_MAP`; `is_holiday`/`is_near_holiday` resolved against 2015 OPM federal holidays when optional `day` (`1–31`) or `date` (`YYYY-MM-DD`) is provided (`0` otherwise). |
| **Route Kinetics** | 3 | `distance_miles` (`int16`), `scheduled_duration_minutes` (`float32`), `scheduled_speed_mph` (`float32`) | Uses provided values or looks up median distance/duration from `route_geometry.parquet` (8,570 routes); unseen routes default to `800.0` mi / `120.0` min. Speed is bounded to `[50.0, 750.0]` mph with duration $\ge 5$ min. |
| **Scheduled Congestion** | 3 | `origin_hourly_sched_dep` (`int16`), `dest_hourly_sched_arr` (`int16`), `origin_congestion_ratio` (`float32`) | `origin_baseline_hourly_dep` from `origin_congestion_baseline.parquet` (fallback `6.1004`). Uses supplied `airport_traffic` or applies diurnal multiplier (`1.35×` rush hours, `0.5×` night, `1.0×` midday). Destination arrivals default to global baseline `6.1004`. |
| **Historical Statistics** | 12 | `*_hist_flight_count` (`int32`), `*_hist_delay_rate` (`float32`), `*_hist_mean_delay` (`float32`) for `airline`, `origin`, `dest`, `route` | Read from `*_latest_train.parquet` frozen at `2015-07-31`. Unseen carriers/airports/routes safely fall back to neutral domain priors: `count = 0`, `PRIOR_DELAY_RATE = 0.20`, `PRIOR_MEAN_DELAY = 0.0`. |
| **Categoricals** | 3 | `AIRLINE`, `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT` (`category`) | Encoded with training `OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)`. |

---

## 5. Classifier, Regressor, Probability Recalibration & TreeSHAP

### Dual Model Roles & Verified Metrics
Models were trained chronologically (`train`: 3,332,937 Jan–Jul; `val`: 966,109 Aug–Sep; `test`: 1,414,962 Oct–Dec) without target or post-departure leakage (`15` leakage columns quarantined in `src/preprocessing/leakage_guard.py`).

1. **Classifier (`classifier_lgb.pkl` — `P(ARRIVAL_DELAY > 15 min)`):**
   - Weighted LightGBM (`scale_pos_weight = 4.0723`, 317 trees, early stopping monitoring validation AUC with `first_metric_only=True`).
   - Validation ($N=966,109$): ROC-AUC `0.6588`, PR-AUC `0.2436`, F1 `0.3307` (@ $\tau_{\text{raw}}=0.510$). Outperformed Logistic Regression (`0.6486` val ROC-AUC) and unweighted LightGBM (`0.6573` val ROC-AUC, `0.3288` opt-F1).
   - Untouched Test ($N=1,414,962$): ROC-AUC **`0.6227`**, PR-AUC **`0.2202`**, F1 **`0.3012`**, Precision `0.2128`, Recall `0.5152`, Accuracy `0.6315`.
2. **Regressor (`regressor_lgb.pkl` — `delay_minutes`):**
   - LightGBM L1 (`objective='regression_l1'`, 177 trees), selected over Huber (`alpha=0.9`, val MAE `17.45`) and Ridge (`18.68`) by achieving lower validation MAE (`17.10` min).
   - Untouched Test ($N=1,414,962$): MAE **`17.81` min**, MedAE **`9.81` min**, RMSE `38.59` min, $R^2$ `-0.0094`. Outperforms the strictly leakage-free training-mean baseline ($\bar{y}_{\text{train}} = 6.07$ min evaluated on Test $\to$ MAE **`21.57` min**) by `3.76` minutes per flight. Negative regression outputs (early arrivals) are preserved without zero-clipping.

### Single-Pass Analytical Bayes Probability Recalibration
Because training with `scale_pos_weight = w = 4.07233` shifts predicted log-odds upward by $\ln(w) \approx 1.404$, raw model outputs overestimate delay probability (mean raw test prediction `44.71%` vs true `15.42%`, Brier `0.2282`).

`predict_lgbm_calibrated()` in `src/models/classifier.py` applies analytical Bayes odds recalibration **once** in the inference layer without altering `classifier_lgb.pkl`:
$$p_{\text{cal}} = \frac{p_{\text{raw}}}{p_{\text{raw}} + w \cdot (1 - p_{\text{raw}})}$$
- **Test Brier Score:** Improved from `0.2282` (raw) to **`0.1326`** (calibrated); Validation Brier improved from `0.2280` to **`0.1282`**.
- **Consistent Decision Boundary:** Raw threshold $\tau_{\text{raw}} = 0.510$ maps monotonically to $\tau_{\text{cal}} = 0.203557$ (`0` decision mismatches across all `966,109` validation and `1,414,962` test records).
- **Operational Risk Tiers (`PredictionService.predict`):**
  - `LOW`: $p_{\text{cal}} < 0.15$
  - `MODERATE`: $0.15 \le p_{\text{cal}} < 0.30$ (contains $\tau_{\text{cal}} \approx 0.2036$)
  - `HIGH`: $p_{\text{cal}} \ge 0.30$

### Native TreeSHAP Attribution Generation
`PredictionService.predict()` extracts exact Shapley log-odds contributions directly from the trained LightGBM booster:
```python
X_arr, _ = _prepare_lgb_X(df_feat, cat_encoders=self.mm.clf_cat_encoders, fit=False)
shap_values = self.mm.classifier.booster_.predict(X_arr, pred_contrib=True)[0]
feature_shaps = shap_values[:-1]  # First 32 values exclude log-odds bias
```
The top 6 drivers ranked by $|\phi_i|$ are returned in `feature_contributions` with `direction` (`"increase"` vs `"decrease"`), alongside risk factor strings for features with $\phi_i > 0.15$.

---

## 6. REST API Endpoints Reference

All endpoints except `/` are mounted under `/api/v1`:

| Method | Path | Request / Query Parameters | Response Model & Behavior |
|:---|:---|:---|:---|
| `GET` | `/` | — | Root metadata (`name`, `version`, `status`, `docs_url`, `api_v1_prefix`) |
| `GET` | `/api/v1/health` | — | `HealthResponse`: `status`, `model_loaded`, `version`, UTC `timestamp` |
| `POST` | `/api/v1/predict` | JSON body `PredictRequest`: `airline`, `origin`, `destination`, `departure_hour` (`0–23`), `day_of_week` (`1–7`), `month` (`1–12`), optional `day`, `date`, `scheduled_duration_minutes`, `distance_miles`, `visibility`, `wind_speed`, `precipitation`, `airport_traffic` | `PredictResponse`: calibrated `delay_probability`, signed `predicted_delay_minutes`, `risk_level`, `confidence`, `major_risk_factors`, top-6 TreeSHAP `feature_contributions`, `suggested_actions` |
| `GET` | `/api/v1/dashboard/overview` | Optional `date_from`, `date_to`, `airline` | `DashboardOverview`: 2015 census KPIs (`model_roc_auc: 0.6227`), 12-month trend, carrier delay rates, diurnal hourly curve, top cache-scored high-risk flights, congestion alerts, empty `weather_alerts` |
| `GET` | `/api/v1/flights` | `page` (`>=1`), `page_size` (`1–200`), `airline`, `origin`, `destination`, `risk_level`, `sort_by`, `sort_order`, `search`, `date_from`, `date_to` | `FlightsResponse`: paginated records from 5K LightGBM-scored test cache (`cached_flights_5k.parquet`), resolving IATA and DOT IDs bidirectionally |
| `GET` | `/api/v1/airports/congestion` | Optional `airport` (default `ATL`), `date_from`, `date_to` | `CongestionResponse`: 24-hour diurnal departure/arrival density for requested airport + summaries for 10 major U.S. hubs |
| `GET` | `/api/v1/weather` | Optional `airport`, `date_from`, `date_to` | `WeatherResponse`: returns `{"weather_records": [], "airport_summary": []}` (`200 OK`) when external NOAA feed is unconfigured |
| `GET` | `/api/v1/reports` | Same filter/pagination params as `/flights` + optional `format` | `ReportsResponse`: operational flight risk log + 7-hub `airport_risk_summary` |

---

## 7. Automated Testing

The pytest suite in `tests/` verifies data conservation, leakage quarantine, feature schema alignment, calibration mathematics, REST schemas, and E2E integrations:

```powershell
cd C:\project131\backend
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

| Test Suite File | Cases | Verified Scope |
|:---|---:|:---|
| `tests/test_stage2_1.py` | 9 | Raw immutability, row conservation (`5,819,079`), target integrity, 15 leakage cols quarantined |
| `tests/test_stage2_2.py` | 10 | Strict chronological monotonicity & partition conservation (`3,332,937` / `966,109` / `1,414,962`) |
| `tests/test_stage2_3.py` | 10 | 32-feature schema consistency, speed bounds, cold-start priors, future-perturbation zero leakage |
| `tests/test_stage2_4.py` | 26 | Model loading, AUC early stopping invariance, Bayes calibration bounds/monotonicity, 4-segment coverage |
| `tests/test_stage2_5.py` | 15 | All 7 FastAPI routes, single-pass calibration enforcement, negative delay preservation, 422 validation, CORS |
| `tests/test_stage2_6.py` | 7 | OPM holiday computation, bidirectional IATA/DOT mapping (`ORD`/`13930`), 5K pre-scored cache, sorting |
| **Total** | **77** | **77 Passed (0 Failed)** |

---

## 8. Model Limitations & Historical-Data Constraints

1. **Frozen Training-Boundary Lookups (`2015-07-31`):** `*_latest_train.parquet` and `origin_congestion_baseline.parquet` freeze carrier/airport delay rates and congestion baselines at the end of the training split to eliminate future leakage. Queries targeting post-2015 schedules face carrier-network distribution shift.
2. **Unconfigured Live Weather Telemetry:** `src/features/weather.py` (`WEATHER_AVAILABLE = False`) and `GET /api/v1/weather` do not connect to a live NOAA METAR/TAF feed. Optional weather fields on `PredictRequest` are API contract placeholders not ingested into the 32-feature model vectors.
3. **October 2015 DOT Numeric Airport Codes:** BTS raw logs switched from 3-letter IATA codes to 5-digit DOT IDs in October 2015. `DataService` bridges all 307 Q4 IDs cleanly via `dot_to_iata.json` (`test.parquet` historical lookup rows for unseen numeric IDs during Stage 2.3 feature generation gracefully fell back to Empirical Bayes priors).
4. **Severe Delay Underestimation & Moderate Ranking Power:** Pre-departure-only classification achieves `0.6227` Test ROC-AUC (`21.28%` precision / `51.52%` recall at $\tau_{\text{cal}} = 0.2036$), and L1 regression incurs `133.36` min MAE on severe `> 60` min cascading delays that stem from en-route ATC/weather/mechanical disruptions.
5. **Pre-Scored 5,000-Row Table Sample:** `/api/v1/flights` and `/api/v1/reports` query a stratified 5,000-flight subset (`cached_flights_5k.parquet`, sampled every 283rd row from `test.parquet`) to keep startup cache loading around `4.2 ms`.
6. **Non-Runtime Hardcoded Figure Path:** `src/evaluation/plots.py` defines a default `FIGURES_DIR = Path("C:/project131/backend/reports/figures")` for offline plot generation; runtime API modules resolve all paths dynamically relative to `Path(__file__)`.
7. **Unused Filter Query Parameters on Static Aggregates:** `DataService.get_dashboard_overview()` and the aggregate summary blocks in `/api/v1/reports` reflect full-dataset constants and do not dynamically re-aggregate on `date_from`/`date_to`.
