# FlightSense — AI-Powered Aviation Intelligence Platform

> **Predict Smarter. Fly Better.**

- **Live Frontend URL:** https://miniproject-aviationanalysis-frontend.onrender.com/
- **Team 19 — Team Vortex:** B.Tech (CS AIML), GLA University, Mathura
- **Team 19 — Members Name:** Shourya Bansal, Piyush Yadav, Shivam Khandelwal, Shraddha Sharma
- **Status:** Completed End-to-End Application

**FlightSense** is an **AI-Powered Aviation Intelligence Platform** that predicts flight delays, analyzes airport congestion, provides explainable AI insights, and supports aviation operational decisions. Built as a full-stack aviation analytics and machine learning web application, it estimates U.S. domestic commercial flight arrival delay risk (`> 15` minutes) and expected arrival delay duration (in minutes) using strictly **pre-departure** schedule, route kinematics, airport congestion, and leakage-safe historical statistics.

Unlike naive prototypes that accidentally leak post-departure outcomes (`DEPARTURE_DELAY`, `TAXI_OUT`, `AIR_TIME`), this system enforces a strict 15-column leakage quarantine, chronological train/validation/test partitioning across `5,714,008` completed 2015 U.S. DOT/BTS flights, analytical Bayes probability calibration, native LightGBM C++ TreeSHAP explanations, a FastAPI REST backend, and a 7-page React + TypeScript dashboard.

---

## 1. Key Capabilities

- **Dual LightGBM Inference (`classifier_lgb.pkl` & `regressor_lgb.pkl`):**
  - Binary classifier (`317` trees, `scale_pos_weight = 4.0723`) estimates `P(arrival_delay > 15 min)`.
  - Continuous L1/MAE regressor (`177` trees, `objective='regression_l1'`) estimates signed delay duration in minutes (preserving negative early-arrival predictions).
- **Analytical Bayes Probability Recalibration:** Reverses class-weight log-odds inflation at inference time without modifying the saved booster (`0.2282` raw Test Brier $\to$ **`0.1326`** calibrated Test Brier), maintaining 100% binary decision equivalence ($\tau_{\text{raw}} = 0.510 \leftrightarrow \tau_{\text{cal}} = 0.203557$).
- **Native LightGBM TreeSHAP Explanations:** `POST /api/v1/predict` computes exact TreeSHAP feature contributions (`pred_contrib=True`) across all `32` engineered features and maps top drivers to human-readable operational factors and mitigation recommendations.
- **Bidirectional IATA / DOT Airport Mapping:** Resolves the `307` five-digit DOT numeric airport IDs introduced in October 2015 BTS records (`dot_to_iata.json`) to standard 3-letter IATA codes across prediction, flight search, congestion, and reporting endpoints.
- **2015 U.S. OPM Holiday Awareness:** Evaluates optional `day` or `date` (`YYYY-MM-DD`) fields against 2015 U.S. federal holidays and $\pm 2$-day travel surge windows.
- **Honest Unconfigured Weather Handling & Demo Fallback:** `GET /api/v1/weather` returns empty arrays (`200 OK`) when no live NOAA feed is configured without fabricating telemetry, and Weather inputs on Flight Predictions are explicitly marked disabled. If the backend server is offline, the React frontend switches cleanly into an indicated Demo Mode.

---

## 2. Seven Application Pages & Interactive Features

| Route | Page | Description & Data Source |
| :--- | :--- | :--- |
| `/` | **Command Center** | Live 2015 KPIs (`5,714,008` completed flights, `1,023,498` delayed, `4.4 min` mean delay, test ROC-AUC `0.623`), interactive `CARRIER FILTER` across all 14 airlines, monthly delay trends, airline delay rates, 24-hour traffic volume, hub congestion alerts, and top 6 high-risk flights (`GET /api/v1/dashboard/overview`). |
| `/predictions` | **Flight Predictions** | Single-flight delay prediction form populated with all `14` airlines and `322` airports (`GET /api/v1/metadata`), optional baseline-derived `airport_traffic`, explicitly disabled unconfigured NOAA weather fields, inline `origin != destination` + HTTP `422` validation, probability gauge, signed delay estimate, normalized TreeSHAP bars, risk factors, and suggested actions (`POST /api/v1/predict`). |
| `/congestion` | **Airport Congestion** | Genuine 24-hour diurnal departure/arrival traffic density, empirical delay rates, peak bottleneck hours, and alert counts across `10` major U.S. hub buttons plus an `Other airport` selector covering all `322` airports (`GET /api/v1/airports/congestion`). |
| `/weather` | **Weather Intelligence** | Queries `GET /api/v1/weather` and truthfully displays `LIVE WEATHER TELEMETRY UNAVAILABLE` (`200 OK`, zero fabricated weather records) when no live NOAA METAR/TAF provider is connected. |
| `/explainability` | **Explainable AI** | Loads real cached flights (`GET /api/v1/flights`), computes live TreeSHAP attributions via `POST /api/v1/predict`, supports custom inline `Airline/Origin/Destination/Hour/Month/Day` scenario explanation, and visualizes relative SHAP shares (`<= 100%`) and signed predictions. |
| `/reports` | **Operational Reports** | Server-side search (supports full flight strings like `WN2900` or IATA/DOT airport codes), filtering, sorting, and pagination (`50` rows/page) across `5,000` model-scored test flights (`cached_flights_5k.parquet`), hub risk breakdown, and filtered CSV download (`GET /api/v1/reports?format=csv`). Also receives `?search=...` from the global topbar search bar. |
| `/settings` | **Settings** | Runtime API Base URL editor (`Apply & Test` / `Reset` persisted in `localStorage`), live backend status check, endpoint reference table, and ML stack overview (`LightGBM (Classifier + L1 Regressor)`). |

---

## 3. System Architecture

```text
+-----------------------------------------------------------------------------------+
|                        React 19 + TypeScript + Vite Frontend                      |
|                              http://127.0.0.1:5173                                |
|                                                                                   |
|  Topbar (Global Search -> /reports?search=..., Alerts Bell Popover, API Status)   |
|  Routes: /  /predictions  /weather  /congestion  /explainability  /reports  /settings
+-----------------------------------------+-----------------------------------------+
                                          | Axios HTTP / JSON (CORS)
                                          v  VITE_API_BASE_URL=http://localhost:8000/api/v1
+-----------------------------------------------------------------------------------+
|                            FastAPI + Uvicorn Backend                              |
|                              http://127.0.0.1:8000                                |
|                                                                                   |
|  Routes (/api/v1): /health, /metadata, /predict, /dashboard/overview, /flights,   |
|                    /airports/congestion, /weather, /reports (JSON & CSV)          |
|                                                                                   |
|  Services:                                                                        |
|    - PredictionService : 32-feature synthesis, DOT->IATA resolution, Bayes        |
|                          calibration, native TreeSHAP contributions               |
|    - DataService       : 5K pre-scored cache, 2015 completed-flight aggregates,   |
|                          IATA/DOT search, dynamic risk & CSV reporting            |
|    - ModelManager      : Startup singleton + lazy one-time Parquet aggregation    |
+-----------------------------------------+-----------------------------------------+
                                          | Loads locally on startup
                                          v
+-----------------------------------------------------------------------------------+
|                     Trained Models, Metadata & Runtime Data                       |
|                                                                                   |
|  backend/saved_models/                   backend/data/                            |
|   - classifier_lgb.pkl (317 trees)        - raw/airlines.csv, raw/airports.csv    |
|   - regressor_lgb.pkl  (177 trees)        - processed/completed_flights.parquet   |
|   - *_cat_encoders.pkl, threshold.pkl     - processed/lookups/*.parquet & .json   |
|   - model_metadata.json                     (cached_flights_5k, latest_train,     |
|                                              route_geometry, dot_to_iata.json)    |
+-----------------------------------------------------------------------------------+
```

---

## 4. Technology Stack

| Layer | Technologies & Verified Versions |
| :--- | :--- |
| **Frontend Core** | React `^19.3.1`, TypeScript `~7.0.2`, Vite `^8.3.6`, React Router DOM `^7.18.6` |
| **Frontend UI & Charts** | Tailwind CSS `^4.3.5` (`@tailwindcss/vite`), Recharts `^3.11.0`, Lucide React `^1.77.0`, Axios `^1.21.1` |
| **Backend API** | Python `3.14.8`, FastAPI `0.165.0`, Uvicorn `0.54.0`, Pydantic `2.14.4` |
| **ML & Data Processing** | LightGBM `4.7.0`, Scikit-learn `1.9.1`, Pandas `3.0.6`, NumPy `2.5.3`, PyArrow `26.0.1`, SciPy `1.18.1` |
| **Testing & Plotting** | Pytest `9.2.0`, HTTPX `0.28.1`, Matplotlib `3.11.2`, Seaborn `0.13.2`, Tabulate `0.10.0` |

---

## 5. ML Methodology & Verified Evaluation Results

### Chronological Data Split & Leakage Quarantine
- **Source Records:** `5,819,079` 2015 U.S. DOT/BTS domestic flights $\to$ `5,714,008` completed flights (`98.19%`), `89,884` cancelled (`1.54%`), `15,187` diverted (`0.26%`).
- **Leakage Columns Quarantined (`15` dropped):** `DEPARTURE_TIME`, `DEPARTURE_DELAY`, `TAXI_OUT`, `WHEELS_OFF`, `ELAPSED_TIME`, `AIR_TIME`, `WHEELS_ON`, `TAXI_IN`, `ARRIVAL_TIME`, `AIR_SYSTEM_DELAY`, `SECURITY_DELAY`, `AIRLINE_DELAY`, `LATE_AIRCRAFT_DELAY`, `WEATHER_DELAY`, and `CANCELLATION_REASON`. (`ARRIVAL_DELAY` is used solely to derive targets and excluded from all `32` features.)
- **Strict Temporal Partitions:**
  - **Train (Jan 1 – Jul 31, 2015):** `3,332,937` rows (`58.33%`, `19.71%` delayed, `scale_pos_weight = 4.0723`)
  - **Validation (Aug 1 – Sep 30, 2015):** `966,109` rows (`16.91%`, `15.35%` delayed)
  - **Test (Oct 1 – Dec 31, 2015):** `1,414,962` rows (`24.76%`, `15.42%` delayed)
- **32 Pre-Departure Features:** `11` temporal (cyclic encodings, season, 2015 U.S. OPM holidays), `3` route geometry/speed features, `3` scheduled traffic/congestion features, `12` expanding empirical Bayes historical stats frozen at `2015-07-31`, and `3` native LightGBM categoricals (`AIRLINE`, `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT`).

### Task A — Binary Delay Classification (`delay_binary`, >15 min)
- **Selected Model:** Weighted LightGBM (`317` trees, `scale_pos_weight = 4.0723`) with decision threshold $\tau_{\text{raw}} = 0.510 \leftrightarrow \tau_{\text{cal}} = 0.203557$ tuned on validation max-F1.

| Model / Partition | ROC-AUC | PR-AUC | F1 | Precision | Recall | Accuracy | Brier (Raw $\to$ Cal) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Weighted LightGBM (Validation, $N=966,109$)** | `0.6588` | `0.2436` | `0.3307` | `0.2293` | `0.5932` | `0.6315` | `0.2280` $\to$ **`0.1282`** |
| **Unweighted LightGBM (Validation, $\tau=0.220$)** | `0.6573` | `0.2436` | `0.3288` | `0.2289` | `0.5836` | `0.6343` | `0.1300` |
| **Logistic Regression (Test, $N=1,414,962$)** | `0.6160` | `0.2363` | `0.2985` | `0.1882` | `0.7211` | `0.4775` | `0.3610` |
| **Selected Weighted LightGBM (Test, $N=1,414,962$)** | **`0.6227`** | **`0.2202`** | **`0.3012`** | **`0.2128`** | **`0.5152`** | **`0.6315`** | `0.2282` $\to$ **`0.1326`** |

### Task B — Continuous Delay Regression (`delay_minutes`)
- **Selected Model:** LightGBM L1 (`objective='regression_l1'`, `177` trees, validation MAE `17.10` min vs Huber `17.45` min).

| Model / Baseline (Test, $N=1,414,962$) | MAE (min) | MedAE (min) | RMSE (min) | $R^2$ |
| :--- | ---: | ---: | ---: | ---: |
| **Leakage-Free Train-Mean Baseline ($\bar{y}_{\text{train}} = +6.07$ min)** | `21.57` | — | `38.61` | — |
| **Ridge Regression (`alpha=1.0`)** | `23.58` | `16.27` | `40.12` | `-0.0911` |
| **Selected LightGBM L1 Regressor** | **`17.81`** | **`9.81`** | `38.59` | `-0.0094` |

### Verified Evaluation Figures (`backend/reports/figures/`)

| Classifier Test ROC (`AUC = 0.6227`) | Bayes Probability Calibration |
| :---: | :---: |
| ![ROC Curve](backend/reports/figures/roc_curve.png) | ![Calibration Curves](backend/reports/figures/calibration_curves.png) |

---

## 6. Installation & Execution Instructions (Windows / Fresh Clone)

Pre-trained model artifacts (`backend/saved_models/`), reference CSVs (`airlines.csv`, `airports.csv`), runtime lookups (`backend/data/processed/lookups/`), and `completed_flights.parquet` are already included in this repository so you do **not** need to retrain models or download the 565 MiB raw dataset to run the application.

### Prerequisites
- **Python 3.14.x (64-bit)** (verified with Python `3.14.8`; check *"Add python.exe to PATH"* on Windows)
- **Node.js (v18+, verified with v26.13.1) & npm**
- **Microsoft Visual C++ Redistributable (x64)** recommended on clean Windows 11 systems for binary Python wheels (`lightgbm`, `pyarrow`, `scipy`)

### 1. Backend Environment Setup
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
*(If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser` once or invoke `.\.venv\Scripts\python.exe` directly.)*

### 2. Frontend Environment Setup
From the repository root:
```powershell
npm install
```
Ensure root `.env` contains:
```env
VITE_API_BASE_URL=http://localhost:8000/api/v1
```

### 3. Run the Application
- **Option A — One-Click Windows Dual Launcher:**
  ```cmd
  run_app.bat
  ```
- **Option B — Manual Dual Terminals:**
  - Terminal 1 (from `backend\`):
    ```powershell
    .\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
    ```
  - Terminal 2 (from repository root):
    ```powershell
    npm run dev -- --host 127.0.0.1 --port 5173
    ```
Open **`http://127.0.0.1:5173`** in your browser and verify the topbar badge reads **`API Connected`**. Swagger API docs are served at **`http://127.0.0.1:8000/docs`**.

### 4. Verification Commands
- **API & Integration Test Suite (`40` tests):**
  ```powershell
  cd backend
  .\.venv\Scripts\python.exe -m pytest tests/test_stage2_5.py tests/test_stage2_6.py tests/test_stage3_2.py -v
  ```
- **Frontend Production Build:**
  ```powershell
  npm run build
  ```

---

## 7. REST API Endpoints (`/api/v1`)

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Service status, `model_loaded` boolean, API version, UTC timestamp |
| `GET` | `/api/v1/metadata` | Reference list of all `14` airlines and `322` airports (`{airlines, airports}`) |
| `POST` | `/api/v1/predict` | Synthesizes 32 features; returns calibrated `delay_probability`, signed `predicted_delay_minutes`, `risk_level`, `confidence`, TreeSHAP `feature_contributions`, `major_risk_factors`, and `suggested_actions` |
| `GET` | `/api/v1/dashboard/overview` | 2015 KPIs (`date_from`, `date_to`, `airline` filters), delay trend, airline rates, 24h traffic, congestion alerts, top 6 high-risk flights |
| `GET` | `/api/v1/flights` | Paginated, sortable, filterable query over `5,000` scored test flights (`search`, `airline`, `origin`, `destination`, `risk_level`, `date_from`, `date_to`) |
| `GET` | `/api/v1/airports/congestion` | Real 24h arrival/departure volumes, empirical delay rates, and hub summaries for any IATA or DOT airport code |
| `GET` | `/api/v1/weather` | Honest unconfigured telemetry response (`{"weather_records": [], "airport_summary": []}`) |
| `GET` | `/api/v1/reports` | Operational report flights, airport risk breakdown, and `format=csv` export |

---

## 8. Dataset Provenance & Obtaining Excluded Raw Files

Primary training and evaluation used the **2015 U.S. DOT/BTS Flight Delays and Cancellations** dataset:
- **Kaggle Dataset:** https://www.kaggle.com/datasets/usdot/flight-delays
- **U.S. Bureau of Transportation Statistics (TranStats):** https://transtats.bts.gov/

### Excluded from Git Repository
To comply with GitHub file-size limits and keep repository clones lightweight (~`77 MiB`), the following offline/raw files are intentionally excluded via `.gitignore`:
- `backend/data/raw/flights.csv` (`564.96 MiB` — exceeds GitHub's 100 MiB file limit; unused at runtime)
- Offline ETL/training/split artifacts (`train.parquet`, `val.parquet`, `test.parquet`, `*_features.parquet`, `*_targets.parquet`, `cancellations.parquet`, `diverted.parquet`, `*_daily_history.parquet`)
- Build/environment caches (`node_modules/`, `.venv/`, `dist/`, `__pycache__/`, `.pytest_cache/`, `backend/scratch/`)

**To recreate offline splits or run Stages 2.1–2.4 tests (`test_stage2_1.py`..`test_stage2_4.py`):**
1. Download `flights.csv` from the Kaggle link above and place it in `backend/data/raw/flights.csv` (alongside existing `airlines.csv` and `airports.csv`).
2. Run in order from `backend/`: `run_stage2_1.py` $\to$ `run_stage2_2.py` $\to$ `run_stage2_3.py` *(optional `run_stage2_4.py` to retrain)*, then run `.\.venv\Scripts\python.exe -m pytest tests/ -v` (`95` total tests).

---

## 9. Known Limitations

1. **No Live Weather Feed Configured:** External NOAA METAR/TAF integration (`backend/src/features/weather.py`) is unconfigured (`WEATHER_AVAILABLE = False`). `/api/v1/weather` returns empty arrays intentionally, and weather inputs on `/predictions` are visibly disabled placeholders.
2. **Static Historical Baselines (`2015-07-31`):** Carrier, airport, and route historical statistics are frozen at the end of the training split (`Jan–Jul 2015`) to avoid future leakage during 2015 evaluation. Because training covered Months 1–7, `encoder['season']` maps `"Fall"` (`-1` fallback) rather than a seen category.
3. **Pre-Departure Signal Ceiling:** Without real-time inbound aircraft tail-turnaround delays or ATC ground-delay programs, pre-schedule features achieve `0.6227` test ROC-AUC and under-predict extreme tail delays (`> 60` min).
4. **Academic Decision-Support Scope:** Intended for operational decision support and academic evaluation rather than autonomous dispatch or safety-critical flight operations.

---

## 10. Team

**Team 19 — Team Vortex**  
**Institute:** B.Tech (CS AIML), GLA University, Mathura

| Member | Role |
| :--- | :--- |
| **Shourya Bansal** (`@Shouryaaa-SB`) | Project Lead |
| **Shivam Khandelwal** | ML / Data Lead |
| **Piyush Yadav** | Backend / Deployment |
| **Shraddha Sharma** | Dashboard / QA |

---

## 11. References

1. **Kaggle / U.S. DOT — 2015 Flight Delays and Cancellations:** https://www.kaggle.com/usdot/flight-delays/data
2. **U.S. Bureau of Transportation Statistics — TranStats:** https://transtats.bts.gov/
3. **FAA — Weather Delay FAQ:** https://www.faa.gov/nextgen/programs/weather/faq
4. **FAA — Traffic Management Overview:** https://www.faa.gov/nextgen/programs/weather/tfm_support/overview
5. **LightGBM Documentation:** https://lightgbm.readthedocs.io/
6. **scikit-learn Documentation:** https://scikit-learn.org/stable/
7. **FastAPI Documentation:** https://fastapi.tiangolo.com/
8. **React & Vite Documentation:** https://react.dev/ / https://vite.dev/
9. **Systematic review of ML flight-delay prediction:** https://doi.org/10.1016/j.asoc.2026.115761
10. **Aircraft ground-handling and TOBT prediction research:** https://doi.org/10.1016/j.trpro.2023.12.009
