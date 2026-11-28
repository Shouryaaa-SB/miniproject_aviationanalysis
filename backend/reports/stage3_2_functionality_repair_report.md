# Project 131 — Stage 3.2 Functionality Repair & Verification Report

**Project:** Predictive Aviation Analytics & Flight Delay Mitigation Engine  
**Root Directory:** `C:\project131\`  
**Backend Directory:** `C:\project131\backend\`  
**Audit Reference:** `C:\project131\backend\reports\stage3_2_functionality_audit.md`  
**Status:** **REPAIRED & VERIFIED END-TO-END**

---

## 1. Executive Summary

Following the Stage 3.2 full-application audit, all eight confirmed defects (`BUG-01` through `BUG-08`) across the FastAPI backend and React + Vite frontend were repaired while strictly preserving:
- All trained LightGBM classifier and regressor artifacts and encoders (`saved_models/`),
- All raw datasets and chronological split artifacts (`data/`),
- Honest unconfigured weather behavior (`GET /api/v1/weather` returns empty records with `200 OK` and weather inputs are explicitly marked inactive in the prediction UI),
- The existing dark-cockpit visual design (`--ink`, `--glass`, `--border`, layout hierarchy), and
- All 57 existing files under `backend/scratch/`.

All automated checks and live end-to-end verifications passed cleanly after the final edits:
- **Backend Automated Test Suite:** `95 passed, 2 warnings in 13.76s` (`77` existing Stages 2.1–2.6 tests + `18` new Stage 3.2 regression test cases in `backend/tests/test_stage3_2.py`).
- **Frontend Production Build (`tsc -b && vite build`):** Exited with code `0` (`2605 modules transformed`, built in `2.32s`).
- **Live Browser End-to-End Verification (`http://127.0.0.1:5173` → `http://localhost:8000`):** Verified across all 7 application pages and global topbar controls with zero JavaScript/console errors and zero failed HTTP requests.

---

## 2. Summary of Confirmed Bugs Resolved

| Bug ID | Root Cause Audited | Repair Implemented | Verification Result |
| :--- | :--- | :--- | :--- |
| **BUG-01** | `AirportCongestion.tsx` fetched only `ATL` on initial mount; backend `get_congestion()` fabricated congestion profiles and omitted non-top-10 hubs from `airport_summary`. | Backend `ModelManager.ensure_aggregates()` computes genuine 24h departure, arrival, and empirical delay rates from `completed_flights.parquet` for all 322 IATA/DOT airports (appending non-top-10 target hubs into `airport_summary`). Frontend `AirportCongestion.tsx` fetches on `selected` changes and includes an `Other airport` selector. | Tested `ORD`, `DFW`, `BOS`, and DOT ID `13930` (`ORD`) via pytest, live API, and live UI click/dropdown flows. |
| **BUG-02** | `ExplainableAI.tsx` hardcoded `mockPredictResponse` & `mockFlightsResponse` even in live mode, and scaled log-odds SHAP values by `* 100` (overflowing bars >100%). | Rebuilt live mode flow to load real flights from `/api/v1/flights`, compute live TreeSHAP attributions via `POST /api/v1/predict`, add an inline `CUSTOM` scenario explainer, normalize bar widths strictly `<= 100%`, and render `formatSignedDelay` + `delayColor`. | Verified switching `AA1230 → WN393` and evaluating `CUSTOM (UA ORD→SFO)` live in browser and API. |
| **BUG-03** | `OperationalReports.tsx` filtered/sorted/paginated only page 1 (50 of 5,000 rows); `get_flights()` split `AIRLINE` and `FLIGHT_NUMBER` so `"WN2900"` failed, lacked `departure_time`/`flight_number` sorting, ignored dates, appended `"Z"` to local timestamps; `get_reports()` hardcoded `airport_risk_summary`. | Backend added concatenated `AIRLINE+FLIGHT_NUMBER` search, full `departure_time`/`flight_number` sorting, `date_from`/`date_to` filtering, dynamic `airport_risk_summary`, local ISO timestamps without `"Z"`, and `format=csv` export. Frontend moved filtering/sorting/pagination server-side with `Prev`/`Next` controls and server CSV download. | Verified searching `"WN2900"` (`1` match), clearing to `5,000` (`Page 1 of 100`), navigating to Page 2, and exporting CSV. |
| **BUG-04** | `/predict` only mapped DOT IDs implicitly after `origin == dest` check, hardcoded `dest_hourly_sched_arr = 6.10`, leaked raw SHAP feature keys for some features, duplicated `major_risk_factors`, and emitted `"Peak departure hour"` for off-peak hours (e.g., `10:00`). | Added explicit DOT-to-IATA normalization + post-resolution `origin != destination` validation (`ValueError` → HTTP `422`), real `airport_arr_hourly` destination lookup, complete 32-feature `FEATURE_DISPLAY_NAMES`, deduplicated `major_risk_factors`, and accurate rush vs non-rush wording. | Verified `13930→11298` equals `ORD→DFW`, `13930→ORD` returns `422`, and `departure_hour=10` avoids rush-hour wording. |
| **BUG-05** | `FlightPredictions.tsx` limited selects to 10 airlines / 15 airports, prefilled unused `airport_traffic=80` & weather placeholders as active inputs, omitted `feature_contributions`, and had no inline `origin !== destination` guard. | Added `GET /api/v1/metadata` (14 airlines, 322 airports) with complete static fallback lists; made `airport_traffic` optional (`"Auto from origin baseline"`); disabled & labeled weather inputs as `"Inactive — live NOAA feed unconfigured"`; rendered normalized TreeSHAP bars and `422` validation messages. | Verified `14` airlines, `322` airports, disabled weather badge, `ORD→ORD` client error, and contrasting live predictions (`AA ORD→DFW` HIGH `+2.1 min` vs `HA HNL→KOA` LOW `-5.6 min`). |
| **BUG-06** | `PredictRequest` accepted empty/whitespace codes (`" "`), invalid calendar dates (`Feb 31`, `"not-a-date"`), and negative/zero durations/distances/traffic without `422`. | Added strict Pydantic validators in `schemas.py` (`min_length=2` non-whitespace, `gt=0` duration/distance, `ge=1` traffic, `calendar.monthrange` validation on `date` and `(month, day)`). | Verified 9 parameterized `422` test cases in `test_stage3_2.py`. |
| **BUG-07** | `get_dashboard_overview()` ignored `date_from`/`date_to`/`airline` filters, returned 5 rows vs `"Showing top 6"`, and reused fabricated congestion alerts. `CommandCenter.tsx` mixed `0.62` and `0.623` ROC-AUC and replaced negative delays with `'—'`. | Backend aggregates `monthly_airline_agg`, `hourly_airline_agg`, and `airport_dep/arr_hourly` honoring date/airline filters, returns top 6 rows, and computes real hub congestion alerts. Frontend added `CARRIER FILTER`, unified `0.623` display, and rendered `formatSignedDelay` + `delayColor`. | Verified `WN` filter shrinks `5,714,008 → 1,242,403` dynamically in live browser and updates the 6-row table. |
| **BUG-08** | Topbar global search input and notification Bell were inert; `Settings.tsx` `API Base URL` did not persist or re-test and showed `"XGBoost / LightGBM"`; `probabilityToColor()` (0.7/0.4) conflicted with calibrated badges (0.30/0.15). | Wired Topbar search `Enter` → `/reports?search=...` (`useSearchParams`), Bell popover showing live `/dashboard/overview` congestion & weather status, Settings `Apply & Test` / `Reset` backed by `localStorage`, corrected ML label to `LightGBM (Classifier + L1 Regressor)`, and unified `probabilityToColor` (`0.30 / 0.15`). | Verified Topbar `ORD` + `Enter`, alert popover toggle, Settings `Apply & Test`, and unified color bands end-to-end. |

---

## 3. Files Created or Modified

### Backend (`C:\project131\backend\`)
- `src/api/schemas.py` — Added `ReferenceItem`, `MetadataResponse`, and strict `PredictRequest` validators (`normalize_non_empty_code`, `validate_route_and_calendar`).
- `src/api/dependencies.py` — Added lazy `ModelManager.ensure_aggregates()` computing yearly/monthly/hourly aggregates from `completed_flights.parquet`.
- `src/api/services/prediction_service.py` — Added `_resolve_airport_code()`, `_lookup_dest_hourly_arr()`, complete 32-key `FEATURE_DISPLAY_NAMES`, factor deduplication, and rush-hour wording fix.
- `src/api/services/data_service.py` — Updated `get_dashboard_overview()`, `get_flights()`, `get_congestion()`, `get_reports()`, and added `get_reference_metadata()`.
- `src/api/routes/health.py` — Added `GET /api/v1/metadata`.
- `src/api/routes/predict.py` — Mapped `ValueError` to HTTP `422`.
- `src/api/routes/reports.py` — Added `format=csv` CSV export via `PlainTextResponse`.
- `tests/test_stage3_2.py` — Added 18 Stage 3.2 regression and multi-scenario tests.

### Frontend (`C:\project131\`)
- `src/types/index.ts` — Added `ReferenceItem`, `MetadataResponse`, and optional diagnostic fields on `Flight` / `ReportFlight`.
- `src/utils/index.ts` — Aligned `probabilityToColor()` to `0.30` / `0.15`, added timezone-safe `formatTime()` / `formatDate()`, added `formatSignedDelay()` and `delayColor()`.
- `src/services/api.ts` — Added runtime base URL persistence helpers (`getApiBaseUrl`, `setApiBaseUrl`, `resetApiBaseUrl`) and `api.getMetadata()`.
- `src/data/mockData.ts` — Added 24h records across demo hubs, populated `predicted_delay_minutes` on mock `Flight` entries, aligned probabilities and local timestamps.
- `src/pages/CommandCenter.tsx` — Added live `CARRIER FILTER`, `0.623` ROC-AUC consistency, `formatSignedDelay` + `delayColor`, and zero-division guard.
- `src/pages/FlightPredictions.tsx` — Integrated `/metadata` dropdowns, disabled/labeled weather inputs, optional `airport_traffic`, `origin !== destination` validation, 422 error display, and normalized TreeSHAP contribution bars.
- `src/pages/AirportCongestion.tsx` — Passed selected hub to `api.getCongestion({ airport })`, added `Other airport` dropdown, renamed Bar series to `'Departures'` and `'Arrivals'`.
- `src/pages/ExplainableAI.tsx` — Replaced static mock live state with `/flights` + `/predict` live TreeSHAP calls, added `CUSTOM` scenario inspector, normalized contribution bars `<= 100%`.
- `src/pages/OperationalReports.tsx` — Added `?search=` query sync, server-side search/filter/sort/pagination (`Prev`/`Next`), `/metadata` filter lists, server CSV download, unified risk/delay colors.
- `src/pages/Settings.tsx` — Added functional `Apply & Test` and `Reset` buttons and accurate model metadata label.
- `src/components/layout/Topbar.tsx` — Wired Enter-key search navigation and live operational alert bell popover.

---

## 4. Verification Record

### 4.1 Backend Automated Test Suite (`pytest`)
Command:
```powershell
C:\project131\backend\.venv\Scripts\python.exe -m pytest C:\project131\backend\tests -v
```
Result: **`95 passed, 2 warnings in 13.76s`**
- Stages 2.1–2.6 suites: `77 passed`
- Stage 3.2 suite (`test_stage3_2.py`): `18 passed` (covering `/metadata`, `WN2900` concatenated search, sorting & date filtering, `/dashboard/overview` filters, `/congestion` across `ORD`/`DFW`/`BOS`/`13930`, dynamic `/reports` summary + `format=csv`, 9 parameterized `422` validation payloads, DOT/IATA inference equivalence & readable TreeSHAP outputs, 6 diverse multi-carrier/route/holiday/unseen-entity scenarios, and truthfully empty `/weather`).

### 4.2 Frontend Production Build (`tsc -b && vite build`)
Command:
```cmd
C:\project131\build_frontend.bat
```
Result: **Exited with code `0`** (`vite v8.3.8`, `2605 modules transformed`, `built in 2.32s`).

### 4.3 Live HTTP Multi-Flight API Verification (`http://127.0.0.1:8000/api/v1`)
Verified against live running uvicorn backend (`Classifier trees=317`, `Regressor trees=177`, thresholds `raw=0.510, cal=0.2036`):
- `GET /health`: `model_loaded = True`
- `GET /metadata`: `14` airlines, `322` airports
- `GET /dashboard/overview?airline=WN`: `total_flights_analyzed = 1,242,403`, `6` high-risk flights
- `GET /flights?search=WN2900&page_size=5`: `total = 1`, `['WN2900']`
- `GET /airports/congestion?airport=BOS`: `24` hourly records, `BOS` present in `airport_summary`
- `POST /predict` multi-flight matrix:
  - `AA ORD -> DFW` (Month 6, Day 19, Hour 18): `p = 0.3342`, `est = +2.1 min`, `HIGH`
  - `HA HNL -> KOA` (Month 2, Day 11, Hour 6): `p = 0.025`, `est = -5.6 min`, `LOW`
  - `NK LAS -> EWR` (Month 11, Day 25, Hour 21): `p = 0.2101`, `est = -4.9 min`, `MODERATE`
  - `DL ATL -> BOS` (Month 12, Day 24, Hour 17): `p = 0.2158`, `est = -3.7 min`, `MODERATE`

### 4.4 Live Browser End-to-End Verification (`http://127.0.0.1:5173`)
Verified in live browser (`API Connected` mode, zero JavaScript/console errors, zero HTTP `>= 400` or failed network requests):
1. **Command Center (`/`)**: Confirmed `0.623` ROC-AUC consistency, 6 high-risk flights, and dynamic KPI updates when switching `CARRIER FILTER` (`5,714,008` → `1,242,403` for `WN`).
2. **Flight Predictions (`/predictions`)**: Confirmed 14 airlines and 322 airports populated, disabled NOAA weather inputs, `ORD → ORD` inline validation error, and contrasting predictions + readable TreeSHAP bars between `AA ORD→DFW` and `HA HNL→KOA`.
3. **Airport Congestion (`/congestion`)**: Confirmed clicking `ORD`, `DFW`, and selecting `BOS` via `Other airport` updated KPIs and hourly stacked `Departures`/`Arrivals` charts cleanly.
4. **Weather Intelligence (`/weather`)**: Confirmed truthful empty state (`LIVE WEATHER TELEMETRY UNAVAILABLE`, zero synthetic records).
5. **Explainable AI (`/explainability`)**: Confirmed switching real flights (`AA1230 → WN393`) and computing `CUSTOM (UA ORD→SFO)` live TreeSHAP explanations with bounded bars (`<= 100%`) and signed delay predictions.
6. **Operational Reports (`/reports`)**: Confirmed searching `"WN2900"`, clearing to `5,000` (`Page 1 of 100`), paging to Page 2, and downloading `project131_report.csv`.
7. **Settings (`/settings`) & Topbar**: Confirmed `LightGBM (Classifier + L1 Regressor)` label, `Apply & Test` / `Reset` controls, live alert popover on Bell toggle, and global search `ORD` + `Enter` routing to `/reports?search=ORD` (`530` matches).

---

## 5. Retained Intentional Constraints & Minor Layout Observations

- **Weather Telemetry (`LIM-01`):** No live NOAA feed is configured; `/api/v1/weather` returns empty arrays with `200 OK`, Weather Intelligence displays an unconfigured status notice, and Flight Predictions weather inputs are visibly disabled placeholders.
- **Season Encoder Behavior (`LIM-02`):** Because training data covers Months 1–7 (`Winter`, `Spring`, `Summer`), `encoder['season']` maps `"Fall"` (Months 9–11) to `-1` intentionally to maintain frozen trained model fidelity without retraining.
- **Responsive Layout Note at Narrow Viewport (`862x694`):** At `862px` width with the sidebar open, `OperationalReports` requires horizontal table scrolling for the rightmost `Factors` column, the disabled `"Unavailable"` input placeholder clips slightly inside the 3-column weather row, and the `API Connected` pill wraps across two lines. None of these affect functionality, desktop viewports, or data accuracy.
