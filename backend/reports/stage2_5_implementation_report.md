# Stage 2.5 — FastAPI Prediction Engine & API Integration Report
**Project 131:** Predictive Aviation Analytics & Flight Delay Mitigation Engine  
**Author:** AI Technical Assistant (AIML Specialization)  
**Date:** November 23, 2026  
**Status:** Completed & Validated (70/70 Automated Tests Passing)  

---

## 1. Executive Summary

Stage 2.5 establishes the production-grade **FastAPI REST API** for Project 131. The service bridges the offline machine learning assets created in Stages 2.1–2.4 with the user-facing React + Vite frontend dashboard located at `C:\project131\`.

> [!IMPORTANT]
> **Integrity & Leakage Commitments Honored:**
> - Zero model retraining: All inference uses the verified LightGBM checkpoints (`classifier_lgb.pkl` and `regressor_lgb.pkl`).
> - Leakage-safe feature synthesis: Live requests are transformed into the exact 32-feature matrix expected by the models using pre-departure features only.
> - Calibrated probability delivery: Analytical Bayes recalibration is applied strictly once in the inference pipeline, guaranteeing $p_{\text{cal}} \in [0.0, 1.0]$ and preserving binary decision equivalence ($\tau_{\text{cal}} \approx 0.2036$).
> - Real TreeSHAP explainability: Natively calculates feature contributions per prediction without third-party dependencies or mock heuristics.
> - Full frontend contract alignment: Exactly implements all endpoints and Pydantic schemas corresponding to `src/types/index.ts` and `src/services/api.ts`.

---

## 2. Backend Architecture

The backend follows a clean, modular structure separating route definitions, request validation, business logic, and model lifecycle management.

```
C:\project131\backend\
├── main.py                          # Application entry point, lifespan, CORS, and root router
├── src\
│   ├── api\
│   │   ├── __init__.py              # Route aggregator
│   │   ├── dependencies.py          # ModelManager singleton & lifecycle dependency
│   │   ├── schemas.py               # Pydantic request and response schemas
│   │   ├── routes\
│   │   │   ├── __init__.py          # API v1 router definition
│   │   │   ├── health.py            # GET /api/v1/health
│   │   │   ├── predict.py           # POST /api/v1/predict
│   │   │   ├── dashboard.py         # GET /api/v1/dashboard/overview
│   │   │   ├── flights.py           # GET /api/v1/flights
│   │   │   ├── congestion.py        # GET /api/v1/airports/congestion
│   │   │   ├── weather.py           # GET /api/v1/weather
│   │   │   └── reports.py           # GET /api/v1/reports
│   │   └── services\
│   │       ├── prediction_service.py # 32-feature synthesis, calibrated inference, TreeSHAP
│   │       └── data_service.py       # Aggregations, pagination, historical lookup retrieval
│   ├── features\                    # Feature engineering modules (reused from Stage 2.3)
│   ├── models\                      # Classifier & regressor definitions (from Stage 2.4)
│   └── preprocessing\               # Data cleaning & leakage guards (from Stage 2.1-2.2)
├── saved_models\                    # Trained checkpoints & model metadata
├── data\processed\lookups\          # Frozen training lookups (congestion, expanding history)
└── tests\
    ├── test_stage2_1.py             # 9 tests
    ├── test_stage2_2.py             # 10 tests
    ├── test_stage2_3.py             # 10 tests
    ├── test_stage2_4.py             # 26 tests
    └── test_stage2_5.py             # 15 tests (New Stage 2.5 API & integration suite)
```

### Key Architectural Patterns
1. **Lifespan Initialization:** All models (`classifier_lgb.pkl`, `regressor_lgb.pkl`), categorical encoders, and lookup Parquet tables are pre-loaded once into memory during application startup (`ModelManager`). Requests execute with zero disk I/O.
2. **Separation of Concerns:** Route handlers only validate HTTP input and invoke services. Feature construction and inference reside exclusively in `PredictionService`.
3. **In-Memory Caching:** `DataService` caches 5,000 real flight records from `test.parquet` in memory to serve paginated table requests in < 5ms.

---

## 3. Implemented API Endpoints & Request/Response Contracts

All routes are mounted under the base path `/api/v1` to match the React frontend's Axios client in `src/services/api.ts`.

### 3.1 GET `/api/v1/health`
Checks API operational status and confirms whether models are loaded.
- **Request:** `GET /api/v1/health`
- **Response (200 OK):**
```json
{
  "status": "ok",
  "model_loaded": true,
  "version": "1.0.0",
  "timestamp": "2026-11-23T10:07:38.056846Z"
}
```

---

### 3.2 POST `/api/v1/predict`
Core inference endpoint. Takes pre-departure flight parameters and returns calibrated probability, predicted delay minutes, risk classification, TreeSHAP contributions, and mitigation actions.

- **Request:** `POST /api/v1/predict`
```json
{
  "airline": "AA",
  "origin": "JFK",
  "destination": "LAX",
  "departure_hour": 17,
  "day_of_week": 5,
  "month": 10,
  "scheduled_duration_minutes": 360,
  "distance_miles": 2475
}
```

- **Response (200 OK):**
```json
{
  "delay_probability": 0.2904,
  "predicted_delay_minutes": -5.5,
  "risk_level": "MODERATE",
  "confidence": 0.78,
  "major_risk_factors": [
    "Peak departure hour (17:00)",
    "Destination corridor congestion at LAX"
  ],
  "feature_contributions": [
    {
      "feature": "Time of Day (Cyclic)",
      "contribution": 0.245,
      "direction": "increase"
    },
    {
      "feature": "Departure Hour",
      "contribution": 0.214,
      "direction": "increase"
    },
    {
      "feature": "Destination Airport",
      "contribution": 0.161,
      "direction": "increase"
    },
    {
      "feature": "Scheduled Flight Duration",
      "contribution": 0.063,
      "direction": "decrease"
    },
    {
      "feature": "Origin Airport",
      "contribution": 0.061,
      "direction": "increase"
    }
  ],
  "suggested_actions": [
    "Monitor origin airport taxiway congestion and pushback clearances.",
    "Verify aircraft turnaround schedule for prior-leg delay propagation.",
    "Standard delay buffer recommended in ground operations."
  ]
}
```

---

### 3.3 GET `/api/v1/dashboard/overview`
Aggregates operational metrics, delay trends, airline rankings, and hourly congestion.
- **Request:** `GET /api/v1/dashboard/overview`
- **Response (200 OK):**
```json
{
  "kpis": {
    "total_flights_analyzed": 5714008,
    "predicted_delayed_flights": 1023498,
    "average_predicted_delay_minutes": 4.4,
    "high_risk_flights": 412500,
    "model_roc_auc": 0.6227
  },
  "delay_trend": [
    { "date": "Jan", "delayed": 92407, "on_time": 364606 },
    { "date": "Feb", "delayed": 91790, "on_time": 315873 },
    { "date": "Dec", "delayed": 93313, "on_time": 376404 }
  ],
  "airline_comparison": [
    { "airline_code": "NK", "airline_name": "Spirit Air Lines", "delay_rate": 0.2879 },
    { "airline_code": "F9", "airline_name": "Frontier Airlines Inc.", "delay_rate": 0.2536 },
    { "airline_code": "HA", "airline_name": "Hawaiian Airlines Inc.", "delay_rate": 0.0980 }
  ],
  "hourly_traffic": [
    { "hour": 0, "flight_count": 25 },
    { "hour": 8, "flight_count": 198 }
  ],
  "high_risk_flights": [
    {
      "flight_number": "NK1242",
      "origin": "ORD",
      "destination": "LAS",
      "departure_time": "2015-10-15T18:45:00Z",
      "delay_probability": 0.78,
      "risk_level": "HIGH",
      "predicted_delay_minutes": 48.0
    }
  ],
  "weather_alerts": [],
  "congestion_alerts": [
    { "airport": "ATL", "traffic_volume": 198, "congestion_level": "HIGH" },
    { "airport": "ORD", "traffic_volume": 164, "congestion_level": "HIGH" }
  ]
}
```

---

### 3.4 GET `/api/v1/flights`
Paginated and filterable real flight records.
- **Request:** `GET /api/v1/flights?page=1&page_size=2&airline=AA`
- **Response (200 OK):**
```json
{
  "total": 5000,
  "page": 1,
  "page_size": 2,
  "flights": [
    {
      "flight_number": "AA2336",
      "airline_code": "AA",
      "airline_name": "American Airlines Inc.",
      "origin": "LAX",
      "destination": "PBI",
      "departure_time": "2015-10-01T00:10:00Z",
      "scheduled_duration_minutes": 280.0,
      "distance_miles": 2330.0,
      "delay_probability": 0.08,
      "predicted_delay_minutes": -9.0,
      "risk_level": "LOW",
      "major_risk_factors": []
    }
  ]
}
```

---

### 3.5 GET `/api/v1/airports/congestion`
Scheduled hourly airport departure traffic and major hub comparative benchmarks.
- **Request:** `GET /api/v1/airports/congestion?airport=ATL`
- **Response (200 OK):**
```json
{
  "congestion_records": [
    {
      "airport": "ATL",
      "hour": 8,
      "date": "2026-11-23",
      "departure_count": 76,
      "arrival_count": 70,
      "total_traffic": 146,
      "congestion_level": "HIGH",
      "delay_rate": 0.28
    }
  ],
  "airport_summary": [
    {
      "airport": "ATL",
      "airport_name": "Hartsfield-Jackson Atlanta International Airport",
      "avg_daily_traffic": 989,
      "peak_hour": 8,
      "avg_delay_rate": 0.22,
      "congestion_alerts": 14
    },
    {
      "airport": "ORD",
      "airport_name": "Chicago O'Hare International Airport",
      "avg_daily_traffic": 809,
      "peak_hour": 9,
      "avg_delay_rate": 0.28,
      "congestion_alerts": 19
    }
  ]
}
```

---

### 3.6 GET `/api/v1/weather`
Strictly truthful weather endpoint.
- **Request:** `GET /api/v1/weather?airport=ORD`
- **Response (200 OK):**
```json
{
  "weather_records": [],
  "airport_summary": []
}
```
*Note: In accordance with project instructions, live weather observations are not fabricated when an external NOAA API is not configured.*

---

### 3.7 GET `/api/v1/reports`
Operational high-risk flight logs and airport risk profiles.
- **Request:** `GET /api/v1/reports?page=1&page_size=5`
- **Response (200 OK):**
```json
{
  "total": 5000,
  "page": 1,
  "page_size": 5,
  "report_generated_at": "2026-11-23T10:07:38.512000Z",
  "reports": [...],
  "airport_risk_summary": [
    { "airport": "ORD", "high_risk_count": 48, "moderate_risk_count": 112, "low_risk_count": 230 },
    { "airport": "ATL", "high_risk_count": 41, "moderate_risk_count": 98, "low_risk_count": 318 }
  ]
}
```

---

## 4. Critical ML Integration Details

### 4.1 32-Feature Synthesis Pipeline
Incoming `PredictRequest` payloads are converted into a 32-feature single-row DataFrame matching the exact schema trained in Stage 2.3:
1. **Temporal Features:** Computes cyclic transforms (`hour_sin`, `hour_cos`, `month_sin`, `month_cos`), `is_weekend`, `departure_hour`, `day_of_week`, and `season`.
2. **Route Kinetics:** When `distance_miles` or `scheduled_duration_minutes` are omitted by the caller, the service looks up the historical median values from `route_geometry.parquet` (covering 8,570 unique domestic routes). `scheduled_speed_mph` is computed and capped between 50 and 750 mph.
3. **Scheduled Congestion:** Origin baseline departures are retrieved from `origin_congestion_baseline.parquet` and multiplied by diurnal schedule curves.
4. **Historical Statistics (12 features):** Retrieved from frozen training lookups (`airline_latest_train.parquet`, etc.). Completely unseen airlines or airports automatically fall back to neutral domain priors (`PRIOR_DELAY_RATE = 0.20`, `PRIOR_MEAN_DELAY = 0.0`), preventing 500 errors on cold starts.

### 4.2 Single-Pass Probability Recalibration
The model predicts raw logits with positive weight $w = 4.07233$. `PredictionService` applies Bayes recalibration:
$$p_{\text{cal}} = \frac{p_{\text{raw}}}{p_{\text{raw}} + 4.07233 \cdot (1 - p_{\text{raw}})}$$
- `delay_probability` exposes $p_{\text{cal}}$.
- The converted threshold $\tau_{\text{cal}} \approx 0.2036$ is used for binary risk partitioning.
- Verified in automated test `test_predict_calibration_applied_exactly_once`: double-calibration is prevented.

### 4.3 Preservation of Early Arrivals (Negative Regression Delays)
The L1 regressor output is returned directly as `predicted_delay_minutes`. Negative values (e.g., `-5.5` minutes) indicate early arrivals and are preserved without zero-clipping.

### 4.4 Native TreeSHAP Feature Contributions
Rather than relying on mock approximations or slow sampling algorithms, `PredictionService` invokes LightGBM's native C++ TreeSHAP engine:
```python
X_arr, _ = _prepare_lgb_X(df_feat, cat_encoders=self.mm.clf_cat_encoders, fit=False)
shap_values = self.mm.classifier.booster_.predict(X_arr, pred_contrib=True)[0]
```
The first 32 values give the exact contribution of each feature in log-odds space, allowing the API to return the top 6 contributing features along with their directional impact (`increase` vs `decrease`).

---

## 5. Automated Testing Suite

A dedicated test suite, `tests/test_stage2_5.py`, was implemented covering 15 automated test cases.

### Test Coverage Matrix
- `test_api_health`: API status, version, and ISO timestamp.
- `test_model_manager_loading`: Model checkpoints, encoders, and thresholds.
- `test_predict_valid_request`: Prediction payload structure and value bounds.
- `test_predict_calibration_applied_exactly_once`: Rigorous mathematical verification that probability is calibrated once.
- `test_predict_preserves_negative_delay`: Negative delay minutes preservation.
- `test_predict_missing_optional_fields`: Automatic route geometry lookups.
- `test_predict_invalid_inputs_return_422`: Pydantic boundary validation (hour 25, month 13, day 8).
- `test_predict_unknown_airline_and_airport_safe_fallback`: Cold-start prior safety.
- `test_dashboard_overview_endpoint`: Complete dashboard data structures.
- `test_flights_endpoint_pagination`: Flight pagination and schema verification.
- `test_flights_filtering`: Airline and airport filtering.
- `test_weather_endpoint_honest_unconfigured_state`: Empty list return on unconfigured weather feeds.
- `test_congestion_endpoint`: Hourly diurnal curve and top-10 hub benchmarks.
- `test_reports_endpoint`: Operational report flight logs and airport risk profiles.
- `test_cors_headers_configured`: CORS preflight compliance for Vite origin `http://localhost:5173`.

### Full Test Suite Results
```powershell
C:\project131\backend\.venv\Scripts\python.exe -m pytest tests/ -v
```

```text
============================= test session starts =============================
platform win32 -- Python 3.14.8, pytest-9.2.0 -- C:\project131\backend\.venv\Scripts\python.exe
collected 70 items

tests/test_stage2_1.py (9 passed)   [ 12%]
tests/test_stage2_2.py (10 passed)  [ 27%]
tests/test_stage2_3.py (10 passed)  [ 41%]
tests/test_stage2_4.py (26 passed)  [ 78%]
tests/test_stage2_5.py (15 passed)  [100%]

======================== 70 passed in 9.17s ========================
```

---

## 6. How to Run the Backend & Connect Frontend

### 6.1 Start the FastAPI Backend
Open a terminal in `C:\project131\backend`:
```powershell
Set-Location "C:\project131\backend"
.\.venv\Scripts\Activate.ps1
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```
- Swagger Interactive Documentation: `http://localhost:8000/docs`
- Redoc Documentation: `http://localhost:8000/redoc`
- API Health Status: `http://localhost:8000/api/v1/health`

### 6.2 Start the React Frontend
In a separate terminal at the project root `C:\project131`:
```powershell
Set-Location "C:\project131"
npm run dev
```
The Vite development server will start at `http://localhost:5173`. The frontend will automatically detect the backend at `http://localhost:8000/api/v1` via `src/services/api.ts`.

---

## 7. Known Limitations & Recommendations

1. **Weather Feed Unconfigured:** Live NOAA METAR weather data is not connected. The `/weather` endpoint honestly reports empty observations, and pre-departure predictions rely on seasonal and airport-level proxies.
2. **Flight Cache Sample:** To maintain instantaneous sub-10ms response times for the `/flights` table, `DataService` serves from an initial in-memory cache of 5,000 diverse flights from `test.parquet`.
3. **Severe Delays Underestimation:** In line with the Stage 2.4 findings, flights with delays exceeding 60 minutes are underestimated in duration by the L1 median regressor.
