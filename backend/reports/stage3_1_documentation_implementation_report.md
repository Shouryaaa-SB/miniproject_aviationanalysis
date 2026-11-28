# Stage 3.1 — Documentation Implementation & Project Finalization Report

**Project:** Project 131 — Predictive Aviation Analytics & Flight Delay Mitigation Engine  
**Root Directory:** `C:\project131\`  
**Backend Directory:** `C:\project131\backend\`  
**Execution Date:** November 26, 2026  
**Status:** Complete & Verified  

---

## 1. Files Created or Modified

| File | Action | Purpose & Scope |
|:---|:---|:---|
| [C:\project131\README.md](file:///C:/project131/README.md) | **Modified** | Replaced default Vite boilerplate with comprehensive project overview, problem statement, objectives, architecture diagram, verified stack, installation/launch instructions, 7-page UI walkthrough, reconciled ML results, verified evaluation figures, API summary, and honest limitations. |
| [C:\project131\backend\README.md](file:///C:/project131/backend/README.md) | **Modified** | Replaced outdated Phase 1 setup draft (`c:\project131\data\backend`) with full documentation of current Stage 2.1–2.6 architecture, `ModelManager`, 32-feature synthesis, analytical Bayes calibration, TreeSHAP generation, `/api/v1` endpoint table, and 77-test pytest breakdown. |
| [C:\project131\backend\requirements.txt](file:///C:/project131/backend/requirements.txt) | **Modified** | Added missing `tabulate>=0.9.0` (`inspect_data.py` uses `DataFrame.to_markdown()`) and conservatively reconciled `fastapi`, `uvicorn[standard]`, and `python-multipart` ranges against the active Python 3.14.8 `.venv`. |
| [C:\project131\run_app.bat](file:///C:/project131/run_app.bat) | **Created** | Dual-window Windows launcher validating `.venv`, Python imports, Node/`fnm`/`npm` availability, `node_modules`, and active port listeners (`8000` / `5173`) before starting FastAPI and Vite in separate console windows. |
| [C:\project131\backend\reports\stage3_1_documentation_implementation_report.md](file:///C:/project131/backend/reports/stage3_1_documentation_implementation_report.md) | **Created** | This Stage 3.1 metric reconciliation, documentation, dependency, launch script, and verification report. |

**Unchanged / Preserved Assets (Verified):**
- **Trained model checkpoints (`backend/saved_models/`):** Untouched (`classifier_lgb.pkl`, `regressor_lgb.pkl`, encoders, thresholds, `model_metadata.json`).
- **Raw & processed datasets (`backend/data/`):** Untouched (`flights.csv`, `airports.csv`, `airlines.csv`, split `.parquet` files, and `lookups/`).
- **Scratch development scripts (`backend/scratch/`):** All **57** files (56 `.py`, 1 `.json`) preserved intact.
- **Application code (`backend/src/`, `backend/main.py`, `src/`):** Unmodified; existing working functionality preserved.
- **Historical reports (`backend/reports/stage2_*.md`, `stage3_final_readiness_audit.md`):** Preserved unaltered as historical audit record.

---

## 2. Phase 1 — Metric Reconciliation Findings

Before writing any performance metrics into `README.md` or `backend/README.md`, every discrepancy flagged in Stage 3.1 was cross-checked directly against `backend/saved_models/model_metadata.json`, earlier verified Stage 2.1–2.6 reports, source modules (`src/preprocessing/leakage_guard.py`, `src/evaluation/metrics.py`, `run_stage2_4.py`), and direct re-scoring against `data/processed/*_features.parquet`, `*_targets.parquet`, and `saved_models/*.pkl`.

| Discrepancy | Conflicting Values | Authoritative Value | Partition, Model, Threshold & Verification Source | Origin of Alternate Value |
|:---|:---|:---|:---|:---|
| **Test ROC-AUC** | `0.6227` vs `0.7289` | **`0.6227`** | **Test set** (`test_features.parquet`, $N=1,414,962$, Oct–Dec 2015); weighted LightGBM classifier (`classifier_lgb.pkl`, 317 trees, `scale_pos_weight=4.0723`, threshold $\tau_{\text{raw}}=0.510 \iff \tau_{\text{cal}}=0.203557$). Confirmed in `model_metadata.json`, `stage2_4_model_evaluation_report.md`, `stage2_4_final_verification_report.md`, `stage2_6_end_to_end_report.md`, `data_service.py`, `reports/figures/roc_curve.png`, and direct pickle evaluation (`0.6227`). | `0.7289` appeared only in `stage3_final_readiness_audit.md` (lines 267, 323, 328) alongside unverified `0.3855` PR-AUC and `0.4419` F1; absent from all Stage 2 artifacts. |
| **Validation ROC-AUC** | `0.6588` vs `0.7303` | **`0.6588`** | **Validation set** (`val_features.parquet`, $N=966,109$, Aug–Sep 2015); selected weighted LightGBM classifier (`classifier_lgb.pkl`, best iter `317`, AUC early stopping). Unweighted candidate (`scale_pos_weight=1.0`, best iter `269`) achieved `0.6573`. Confirmed in `model_metadata.json`, `stage2_4_model_evaluation_report.md`, and direct pickle evaluation (`0.6588`). | `0.7303` appeared only in `stage3_final_readiness_audit.md` (line 266) alongside unverified `best iteration 86`; absent from all Stage 2 artifacts. |
| **Test Brier Score** | `0.1326` vs `0.1384` | **`0.1326`** (calibrated)<br>`0.2282` (raw) | **Test set** ($N=1,414,962$); weighted LightGBM after analytical Bayes recalibration ($p_{\text{cal}} = \frac{p_{\text{raw}}}{p_{\text{raw}} + 4.07233(1 - p_{\text{raw}})}$). (Validation Brier calibrated = `0.1282`, raw = `0.2280`.) Confirmed in `model_metadata.json`, `stage2_4_final_verification_report.md` (`0.132640`), `reports/figures/calibration_curves.png`, and direct computation (`0.1326`). | `0.1384` appeared only in `stage3_final_readiness_audit.md` (lines 268, 332). |
| **Regression Baseline MAE** | `21.57` vs `20.91` (and `19.21`) | **`21.57` min** (Train-mean on Test)<br>`19.21` min (Val-mean on Val) | **Train mean** ($\bar{y}_{\text{train}} = 6.0676$ min from `train_targets.parquet`) evaluated on **Test** ($N=1,414,962$) yields **`21.5691` (`21.57`) min** MAE (vs LightGBM L1 Test MAE **`17.81` min**). Meanwhile `run_stage2_4.py` line 392 called `mean_predictor_baseline(y_val)`, giving `19.21` min (`19.2080`) on **Validation** ($\bar{y}_{\text{val}} = 2.0338$). Confirmed in `stage2_4_final_verification_report.md` (§2.3) and direct Parquet computation. | `20.91` appeared only in `stage3_final_readiness_audit.md` (line 267). |
| **Dropped Leakage Columns** | `15` vs `16` | **`15`** post-departure leakage columns | `LEAKAGE_COLUMNS` in `src/preprocessing/leakage_guard.py` (lines 26–51) defines and drops exactly **`15`** post-departure columns from raw 31-column `flights.csv` (`DEPARTURE_TIME`, `DEPARTURE_DELAY`, `TAXI_OUT`, `WHEELS_OFF`, `ELAPSED_TIME`, `AIR_TIME`, `WHEELS_ON`, `TAXI_IN`, `ARRIVAL_TIME`, `AIR_SYSTEM_DELAY`, `SECURITY_DELAY`, `AIRLINE_DELAY`, `LATE_AIRCRAFT_DELAY`, `WEATHER_DELAY`, `CANCELLATION_REASON`). Raw `ARRIVAL_DELAY` (target source) is dropped separately when constructing the 32 engineered feature matrices. Confirmed in `leakage_guard.py` (`len=15`) and `stage2_1_execution_report.md`. | `16` in `stage3_final_readiness_audit.md` (line 262) likely conflated `ARRIVAL_DELAY` with the 15 post-departure columns (`31 - 15 = 16` remaining raw columns). |
| **Chronological Split Counts** | Verified Parquet vs earlier summary | **Train:** `3,332,937` (`58.33%`)<br>**Val:** `966,109` (`16.91%`)<br>**Test:** `1,414,962` (`24.76%`) | Train: Jan 1 – Jul 31, 2015 (`58.33%`; `657,082` delayed / `2,675,855` on-time); Val: Aug 1 – Sep 30 (`16.91%`; `148,290` / `817,819`); Test: Oct 1 – Dec 31 (`24.76%`; `218,126` / `1,196,836`). Sum = **`5,714,008`** completed flights (`+ 89,884 cancelled + 15,187 diverted = 5,819,079` raw). Verified directly in `train.parquet`, `val.parquet`, `test.parquet`, `*_targets.parquet`, `model_metadata.json`, and `stage2_2_split_report.md`. | Context summary of prior session listed `3,300,534` / `986,590` / `1,426,884`, none of which match the actual datasets on disk. |

> **Additional UI & Codebase Reality Corrections Applied in Stage 3.1:**
> - **Frontend stack & pages:** Frontend uses React `^19.3.1`, TypeScript `~7.0.2`, Vite `^8.3.6` (`8.3.8` installed), Tailwind CSS v4, Recharts 3 (`src/App.tsx`, `package.json`).
> - **`ExplainableAI.tsx` (`/explainability`):** Uses static client-side `mockPredictResponse` / `mockFlightsResponse` payloads (`src/pages/ExplainableAI.tsx` lines 57–59); live TreeSHAP attributions are computed on the backend during `POST /api/v1/predict` (`src/api/services/prediction_service.py` lines 242–288). We did not falsely document a What-If slider or live `/explain` route that does not exist.
> - **Lookups directory path & artifacts:** Actual lookup files live under `backend/data/processed/lookups/` (`*_latest_train.parquet`, `route_geometry.parquet`, `origin_congestion_baseline.parquet`, `dot_to_iata.json`, `cached_flights_5k.parquet`), loaded by `ModelManager` and `DataService`.

---

## 3. Documentation Completed

1. **Root `README.md` (`C:\project131\README.md`):**
   - Problem statement, objectives, and key system capabilities.
   - Accurate ASCII architecture diagram covering React 19 UI, FastAPI `/api/v1` layer, `ModelManager` singleton, and artifact stores.
   - Exact tech stack versions matching `package.json` and `backend/.venv`.
   - Installation prerequisites, dataset provenance, `run_app.bat` quick-start, and manual dual-terminal instructions.
   - Accurate 7-page frontend overview matching every implemented component (`/`, `/predictions`, `/weather`, `/congestion`, `/explainability`, `/reports`, `/settings`).
   - Verified evaluation metrics (Test ROC-AUC `0.6227`, PR-AUC `0.2202`, Test Brier `0.1326`, L1 MAE `17.81` min vs Train-mean baseline `21.57` min).
   - Embedded genuine in-repo figures (`backend/reports/figures/roc_curve.png`, `calibration_curves.png`, `clf_feature_importance.png`, `confusion_matrix.png`).
   - Explicit limitations and future improvements.

2. **Backend `README.md` (`C:\project131\backend\README.md`):**
   - Complete directory layout matching `backend/` files.
   - Environment setup and dependency installation.
   - Startup `ModelManager` singleton and `DataService` 5K cache lifecycle (`~80–86 ms` startup model load, `~4.2 ms` 5K cache load).
   - Complete 32-feature synthesis catalog (`FEATURE_COLUMNS`), OPM holiday handling, route geometry medians, scheduled congestion diurnal scaling, and Empirical Bayes cold-start priors (`p0=0.20`, `mu0=0.0`).
   - Classifier vs Regressor roles, analytical Bayes recalibration equations, monotonic threshold conversion ($\tau_{\text{raw}}=0.510 \leftrightarrow \tau_{\text{cal}}=0.203557$), and native LightGBM C++ TreeSHAP attribution logic.
   - Full `/api/v1` endpoint specification table and 77-test pytest coverage matrix.
   - Historical constraints and caveats (frozen `2015-07-31` lookups, October 2015 DOT code mapping via `dot_to_iata.json`, unconfigured NOAA feed, static dashboard aggregates, `plots.py` default `FIGURES_DIR`).

---

## 4. Dependency Changes (`backend/requirements.txt`)

Inspected active `backend/.venv` (`Python 3.14.8`, `include-system-site-packages = true`) against `requirements.txt`:

1. **Added missing dependency:** Added `tabulate>=0.9.0` (verified installed `0.10.0`), required at runtime when `inspect_data.py` executes `DataFrame.to_markdown()`.
2. **Conservative constraint reconciliation:** Original `requirements.txt` pinned `fastapi==0.115.5` and `uvicorn[standard]==0.32.1`, whereas the working tested environment runs `fastapi==0.165.0` and `uvicorn==0.54.0` (dry-run installation of old pins attempted to downgrade FastAPI, Starlette, and Uvicorn). Updated conservatively to:
   - `fastapi>=0.115.5,<1.0.0`
   - `uvicorn[standard]>=0.32.1,<1.0.0`
   - `python-multipart>=0.0.12`
3. **Preserved existing packages:** Kept `pandas==3.0.6`, `numpy==2.5.3`, `xgboost>=2.1.0`, `fastparquet>=2024.11.0`, `jupyter>=1.1.0`, `ipykernel>=6.29.0`, and all other packages cleanly rather than stripping optional/notebook dependencies.
4. **Verification:**
   - `backend/.venv\Scripts\python.exe -m pip check`: **No broken requirements found.**
   - `backend/.venv\Scripts\python.exe -m pip install --dry-run -r requirements.txt`: Zero downgrades; existing runtime stack satisfied.
   - Isolated clean temporary virtual environment (without `--system-site-packages`) `pip install --dry-run -r requirements.txt`: Resolved all dependencies cleanly on Python 3.14.8 with zero conflicts (temporary venv cleaned up after verification).

---

## 5. Launch Script Behavior (`C:\project131\run_app.bat`)

Implemented `C:\project131\run_app.bat` using relative script anchoring (`%~dp0`) so it functions cleanly when launched from Explorer or CMD:

1. **Backend Checks:** Validates `backend\main.py`, `backend\.venv\Scripts\python.exe`, and importability of `uvicorn`, `fastapi`, and `lightgbm`. Displays explicit troubleshooting commands and pauses on error.
2. **Frontend & `fnm` PATH Resolution:** Validates `package.json`, locates `npm` via `PATH` or falls back automatically to `%APPDATA%\fnm\node-versions\v*\installation` (such as `v26.13.1`) and `%ProgramFiles%\nodejs`, and checks `node_modules`.
3. **Duplicate-Instance Guard:** Queries active TCP listeners via `netstat -ano -p TCP | findstr /C:":8000 " | findstr "LISTENING"` and `findstr /C:":5173 " | findstr "LISTENING"`, skipping launch cleanly if either port is already bound.
4. **Dual Window Launch:** Starts FastAPI (`/D "%BACKEND_DIR%"`, `.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000`) and Vite (`/D "%ROOT_DIR%"`, `npm run dev -- --host 127.0.0.1 --port 5173`) in independent `cmd /k` windows so logs and errors remain visible.
   - *Note on automated runner behavior:* When executed inside a non-interactive Job Object shell that terminates child processes on parent exit (`run_command` non-daemon mode), spawned `cmd /k` sub-processes close with the job; when run interactively on Windows desktop/Terminal or via separate daemon processes, both services remain active on ports `8000` and `5173`. Running `run_app.bat` while both daemon services were active confirmed duplicate detection printed `[SKIP]` for both port `8000` and port `5173`.

---

## 6. Phase 6 Verification Results

All seven verification checks executed directly after all file edits:

| Verification Item | Command / Target | Measured Outcome |
|:---|:---|:---|
| **1. Complete Backend Pytest Suite** | `.\.venv\Scripts\python.exe -m pytest tests/ -v` | **77 passed, 0 failed** (`9.10s`, 1 expected Starlette `httpx` deprecation warning) |
| **2. Frontend Production Build** | `C:\project131\build_frontend.bat` (`tsc -b && vite build`) | **0 errors**, `2,605` modules transformed (`dist/index.html` `0.46 kB`, CSS `9.86 kB`, JS `888.68 kB`) in `15.48s` |
| **3. Backend Startup Test** | `cd C:\project131\backend && .venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000` | Started cleanly; `ModelManager` loaded `Classifier (trees=317)`, `Regressor (trees=177)`, thresholds (`raw=0.510, cal=0.2036`) in **~80 ms** |
| **4. Frontend Startup Test** | `cd C:\project131 && npm run dev -- --host 127.0.0.1 --port 5173` | **VITE v8.3.8 ready in 201 ms**; `GET http://127.0.0.1:5173/` returned `200 OK` (`617` bytes) |
| **5. Health Endpoint Check** | `GET http://127.0.0.1:8000/api/v1/health` | `200 OK`: `{"status": "ok", "model_loaded": true, "version": "1.0.0", "timestamp": "2026-11-26T10:17:15.455682Z"}` |
| **6. Live ML Prediction Request** | `POST http://127.0.0.1:8000/api/v1/predict` (`AA ORD→DFW`, `hour=17`, `day=20`, `month=11`) | `200 OK` in `59.55 ms` (initial request) and `23.64–26.56 ms` across 5 warm requests (`HA LAX→SFO`, `hour=8`, `day=15`). Returned `delay_probability: 0.2607`, `predicted_delay_minutes: -2.8`, `risk_level: "MODERATE"`, `confidence: 0.75`, and 6 TreeSHAP contributions (`Time of Day (Cyclic)` `0.232 increase`, etc.). |
| **7. Launch Script Verification** | `C:\project131\run_app.bat` | Verified exact `.venv`, working directories, port bindings (`8000` / `5173`), `fnm` PATH fallback, preflight error handling, and active-port duplicate `[SKIP]` detection. |

---

## 7. Remaining Limitations

1. **External Weather Telemetry Unconfigured:** `GET /api/v1/weather` returns empty arrays intentionally (`200 OK`), and `PredictRequest` weather fields remain placeholders outside the 32 trained model features.
2. **Static `2015-07-31` Historical Freeze:** Historical delay and congestion tables reflect 2015 training data up to July 31, 2015. Post-2015 predictions face real-world carrier and schedule distribution shift.
3. **Standalone `ExplainableAI.tsx` View:** Uses static client-side `mockPredictResponse` / `mockFlightsResponse` cards rather than querying live `/api/v1/predict` TreeSHAP responses (left untouched per no-redesign restriction).
4. **Duplicate Text Entry in `major_risk_factors`:** In the observed `ORD→DFW` live prediction, because both `hour_sin` and `departure_hour` exceeded `0.15` SHAP contribution, `PredictionService` emitted `"Peak departure hour (17:00)"` twice in `major_risk_factors` (left untouched to preserve existing backend behavior).
5. **Pre-Departure Predictive Ceiling:** Test ROC-AUC (`0.6227`) and severe-delay (`> 60` min) segment MAE (`133.36` min) reflect the structural uncertainty of pre-departure forecasting without live weather radar, ATC delays, or inbound aircraft turn status.
6. **Non-Runtime Hardcoded Plotting Directory:** `src/evaluation/plots.py` line 28 retains `FIGURES_DIR = Path("C:/project131/backend/reports/figures")` for offline evaluation figures; all online API modules resolve paths dynamically.
