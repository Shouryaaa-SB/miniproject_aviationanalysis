# Stage 3.2 — Full Feature Functionality Audit Report

**Project:** Project 131 — Predictive Aviation Analytics & Flight Delay Mitigation Engine  
**Root Path:** `C:\project131`  
**Backend Path:** `C:\project131\backend`  
**Audit Date:** November 26, 2026  
**Scope:** Investigation-only audit of all 7 frontend pages, global layout controls, API contracts, backend services, model inference, lookups, and multi-scenario edge cases (zero code modifications during Phases 1–4).

---

## Executive Audit Summary

End-to-end inspection of the source code, live FastAPI responses (`http://127.0.0.1:8000`), lookup/cache Parquet stores, and live browser interactions across all 7 React pages (`http://127.0.0.1:5173`) identified **3 Critical**, **3 High**, and **2 Medium** software bugs, alongside **2 intended architectural limitations** (unconfigured live NOAA weather telemetry and frozen 2015-07-31 training lookbacks).

Most notably, the user-reported symptom—*"some features appear to work only for particular flights or specific input combinations"*—stems from concrete, traceable defects:
1. **`AirportCongestion.tsx`** works **only for `ATL`** and goes completely blank for the other 9 hubs (`ORD`, `DFW`, `DEN`, `LAX`, `SFO`, `JFK`, `LAS`, `SEA`, `CLT`) because the frontend fetches `GET /api/v1/airports/congestion` once without passing `?airport=<selected>`.
2. **`ExplainableAI.tsx`** ignores the live backend completely and serves hardcoded `mockPredictResponse` SHAP bars across all 6 static mock flights.
3. **`OperationalReports.tsx`** and **`DataService.get_flights()`** fail on searches like `"WN2900"` (returning `0` results for concatenated `AIRLINE + FLIGHT_NUMBER`), paginate only page 1 (`50 / 5,000` rows) client-side with no Next/Prev controls, hide negative L1 delay estimates (`49/50` rows show `'—'`), and return hardcoded airport risk counts.
4. **`FlightPredictions.tsx`** exposes active `Weather Conditions` inputs that have zero effect on inference, restricts dropdowns to 10/14 airlines and 15/322 airports, defaults `airport_traffic` to `80` for small regional airports, and uses mismatched probability color thresholds (`0.70 / 0.40` vs `0.30 / 0.15`).
5. **`PredictionService`** fails to resolve 5-digit Q4 DOT airport IDs (`13930` $\to$ `ORD`), accepts invalid/empty prediction parameters (`airline=""`, `distance_miles=-100`, `day=31` in February), emits duplicate strings in `major_risk_factors`, and leaks raw internal feature names in `feature_contributions`.

---

## Classification Summary Table

| ID | Feature / Page | Issue Summary | Severity |
|:---|:---|:---|:---:|
| **BUG-01** | Explainable AI (`/explainability`) | Hardcodes `mockFlightsResponse` & `mockPredictResponse` in live mode; SHAP bars never update per flight | **Critical** |
| **BUG-02** | Airport Congestion (`/congestion`) | Hourly charts & alerts go completely blank for all 9 airports except `ATL`; backend serves synthetic formula values | **Critical** |
| **BUG-03** | Operational Reports & `/flights` (`/reports`) | `search=WN2900` returns 0 matches; no pagination beyond row 50; 80.5% delays hidden as `'—'`; `departure_time` sort & `date_from`/`date_to` broken; hardcoded airport risk counts | **Critical** |
| **BUG-04** | Flight Predictions UI (`/predictions`) & `utils` | Weather fields pretend to change model output; missing 4 carriers & 307 airports; default traffic `80`; `probabilityToColor` mismatches `RiskBadge` (`0.70/0.40` vs `0.30/0.15`) | **High** |
| **BUG-05** | Prediction Service (`POST /api/v1/predict`) | DOT numeric IDs (`13930`) not mapped to IATA; empty/negative inputs accepted (`200 OK`); duplicate `major_risk_factors`; raw internal SHAP keys; constant `dest_hourly_sched_arr=6.10` | **High** |
| **BUG-06** | Command Center (`/`) & `/dashboard/overview` | Local BTS departure times shifted by browser timezone (`"Z"` suffix); `"Showing top 6"` displays 5 rows; `0.62` vs `0.623`; synthetic hourly curve & ignored query filters; hides negative delays | **High** |
| **BUG-07** | Settings (`/settings`) & `api.ts` | Editing `API Base URL` and clicking `Retry` does nothing; tech stack falsely lists `XGBoost` | **Medium** |
| **BUG-08** | Topbar Chrome (`Topbar.tsx`) | Global search bar and notification bell icon with permanent red dot are non-functional | **Medium** |
| **LIM-01** | Weather Intelligence (`/weather`) | Live NOAA telemetry feed unconfigured; returns empty arrays (`200 OK`) and honest status banner cleanly | **Intended Limitation** / **Working as Expected** |
| **LIM-02** | Frozen Lookups & 5K Cache | Lookups frozen at `2015-07-31`; `"Fall"` unseen in Jan–Jul train encoder; table serves 5,000 stratified Q4 test rows | **Intended Limitation** |

---

## Detailed Audit Findings (Phases 1–3)

### BUG-01 — Explainable AI Uses Static Mock Data in Live Mode & Freezes Feature Contributions
- **Feature/Page Name:** Explainable AI (`src/pages/ExplainableAI.tsx`, `/explainability`)
- **Severity:** **Critical**
- **Steps to Reproduce:**
  1. Start FastAPI (`port 8000`) and React (`port 5173`), confirm Topbar shows `API Connected`.
  2. Navigate to `Explainable AI` (`/explainability`).
  3. Click across the 6 flight buttons (`WN1842`, `AA0234`, `UA1120`, `DL0588`, `NK2241`, `B6 445`).
- **Expected Behaviour:** In live mode (`isDemo === false`), the page should load real flights from `/api/v1/flights` (and/or let the user inspect arbitrary flight parameters), invoke `POST /api/v1/predict`, and update both the chart and contribution detail rows with authentic LightGBM TreeSHAP values for each selected flight.
- **Actual Behaviour:**
  - Zero HTTP requests are sent (`api` is not even imported in `ExplainableAI.tsx`).
  - Only the 6 hardcoded demo flights from `mockFlightsResponse` appear.
  - While header metadata updates between those 6 mock flights, `FEATURE CONTRIBUTION CHART` and `FEATURE CONTRIBUTIONS — DETAIL` stay 100% frozen on `mockPredictResponse` (`Airport Traffic Volume 31%`, `Precipitation Level 22%`, `Departure Hour 15%`, etc.).
  - Line 118 hides delays `<= 0` as `'None'`.
  - Line 32 sets bar width to `${contribution * 100}%`, which would overflow >100% if a raw TreeSHAP log-odds magnitude exceeds `1.0`.
- **Root Cause & Data Flow Trace:**
  `ExplainableAI.tsx` lines 57–60 directly read `mockFlightsResponse.flights` and `const result = mockPredictResponse` unconditionally without calling `api.getFlights()` or `api.predict()`.
- **Recommended Correction:**
  When connected (`!isDemo`), load real scored flights via `api.getFlights`, execute `api.predict` on flight selection (plus support custom flight input/route testing), render actual TreeSHAP `feature_contributions` (normalized relative to max bar value for clean 0–100% widths while displaying exact magnitude and direction), preserve signed negative delays, and use `mockData` only when `isDemo === true`.

---

### BUG-02 — Airport Congestion Charts & Peak Alerts Go Blank for All Airports Except `ATL` (Plus Synthetic Backend Values)
- **Feature/Page Name:** Airport Congestion (`src/pages/AirportCongestion.tsx`, `GET /api/v1/airports/congestion`)
- **Severity:** **Critical**
- **Steps to Reproduce:**
  1. Open `/congestion` while connected to FastAPI. Observe `ATL` displays charts and peak alerts.
  2. Click `ORD`, `DFW`, `DEN`, `LAX`, `SFO`, `JFK`, `LAS`, `SEA`, or `CLT` (top pills or summary table).
- **Expected Behaviour:** Selecting any airport loads its 24-hour departure/arrival volume bars, hourly delay rate line, and peak hour alerts derived from real 2015 aviation records.
- **Actual Behaviour:**
  1. Clicking any hub other than `ATL` updates the KPI strip (`ORD: 809 flights/day, 9:00, 28.0%, 19 alerts`), while **`HOURLY TRAFFIC VOLUME`, `DELAY RATE BY HOUR`, and `PEAK HOUR ALERTS` immediately go completely blank** (zero bars, zero points, zero alert items). Same bug occurs in Demo Mode.
  2. Legend renders raw field keys (`departure_count`, `arrival_count`).
  3. Backend `DataService.get_congestion()` fabricates hourly volume using `base_volume * (1.4 if rush else 0.9)` and hardcodes `d_rate` (`0.28`, `0.18`, `0.08`), `b_rate` (`0.28`, `0.22`, `0.14`, `0.19`), `peak_hour` (`8` or `9`), and `congestion_alerts` (`19`, `14`, `11`).
- **Root Cause & Data Flow Trace:**
  - `AirportCongestion.tsx` (lines 25–34) calls `api.getCongestion()` once without `{ airport: selected }` (`useEffect` only depends on `[isDemo]`). Backend `DataService.get_congestion(airport=None)` defaults `target_airport = "ATL"` and returns only `ATL` rows in `congestion_records`. Line 41 `data.congestion_records.filter(r => r.airport === selected)` then produces `[]`.
  - Backend never reads real hourly schedule/delay distributions from `completed_flights.parquet`.
- **Recommended Correction:**
  - Pre-aggregate real 24-hour departure counts, arrival counts, average daily traffic, actual peak hour, and empirical delay rates per IATA airport (translating Q4 DOT IDs via `dot_to_iata.json`) from `completed_flights.parquet` once during `DataService`/`ModelManager` startup (~0.25s load).
  - Update `AirportCongestion.tsx` to pass `airport: selected` to `api.getCongestion({ airport: selected })` whenever `selected` changes, support all hubs in `mockCongestionResponse` for offline Demo Mode, and format legend labels cleanly (`Departures`, `Arrivals`).

---

### BUG-03 — Operational Reports Search Fails for `"WN2900"`, Lacks Pagination Beyond 50 Rows, Hides 80% of Delays, and Uses Hardcoded Risk Summary
- **Feature/Page Name:** Operational Reports (`src/pages/OperationalReports.tsx`, `GET /api/v1/flights`, `GET /api/v1/reports`)
- **Severity:** **Critical**
- **Steps to Reproduce:**
  1. Open `/reports`. Note `TOTAL RECORDS` = `5,000` while only `50` rows load (`HIGH: 1, MODERATE: 25, LOW: 24`).
  2. Enter `"WN2900"` (Command Center's #1 High-Risk flight) in `SEARCH`. Result: `No records match your filters.`
  3. Call `GET /api/v1/flights?search=WN2900`. Result: `total: 0`.
  4. Select `Airline = AA` + `Risk Level = HIGH` in UI. Result: `No records match your filters.`
  5. Click `Departure` column header to sort desc, or call `/api/v1/flights?sort_by=departure_time&sort_order=desc`.
- **Expected Behaviour:** Backend search matches full `flight_number` (`"WN2900"`), filtering/sorting operates across all 5,000 cached flights with server-backed pagination (`Prev` / `Next`), `date_from`/`date_to` and `departure_time` sorting work properly, signed early-arrival delays (`-4.2 min`) render in green instead of `'—'`, probability bars match `RiskBadge` colors (`0.30 / 0.15`), and `AIRPORT RISK SUMMARY` reflects true cached risk counts.
- **Actual Behaviour:**
  1. `DataService.get_flights()` searches `df["AIRLINE"]` (`"WN"`) and `df["FLIGHT_NUMBER"]` (`"2900"`) independently, never concatenated `"WN2900"`, returning `0` results.
  2. `OperationalReports.tsx` requests page 1 with no query args and filters strictly client-side on those 50 rows; 4,950 records cannot be searched, filtered, or paginated.
  3. `49 of 50` rows on page 1 display `'—'` in `Est. Delay` (`4,027 / 5,000` cached flights have `model_predicted_delay <= 0`).
  4. `DataService.get_flights()` `sort_map` omits `'departure_time'`, leaving ascending/descending departure order broken; `date_from` and `date_to` are silently ignored.
  5. `DataService.get_reports()` lines 511–519 return hardcoded `risk_summaries` (`ORD: 48/112/230`) copied from `mockData.ts`, whereas true 5K counts are `ATL: 101/119/117`, `ORD: 46/110/113`, `LAX: 56/67/50`, etc.
  6. Filter dropdowns in `OperationalReports.tsx` omit `OO`, `EV`, `MQ`, `F9`, `VX` even though those carriers appear in the table; line 196 applies `0.70 / 0.40` thresholds while `RiskBadge` applies `0.30 / 0.15`.
- **Recommended Correction:**
  Fix `DataService.get_flights()` search (`AIRLINE + FLIGHT_NUMBER`), `departure_time` sorting, `date_from`/`date_to` filtering, and dynamic `airport_risk_summary` aggregation; wire `OperationalReports.tsx` to server-side query parameters + pagination controls, display signed predicted delays, align bar color thresholds (`0.30 / 0.15`), and populate complete Q4 airline/airport filter options.

---

### BUG-04 — Flight Predictions UI Weather Inputs Are Inert, Missing 4 Carriers & 307 Airports, Hardcoded Default Traffic (`80`), and Mismatched Risk Gauge Colors
- **Feature/Page Name:** Flight Predictions (`src/pages/FlightPredictions.tsx`) & `src/utils/index.ts`
- **Severity:** **High**
- **Steps to Reproduce:**
  1. Inspect dropdowns (`AIRLINE` has 10 items, `AIRPORT` has 15 items) and `AIRPORT TRAFFIC` default (`80`).
  2. Submit `NK ORD -> DFW` (`June 19, 20:00`) with `Visibility=10, Wind=5, Precip=0`. Re-submit with `Visibility=0.1, Wind=70, Precip=3.0`.
  3. Submit `HA LAX -> SFO` (`March 15, 08:00`) -> `28.0%`, `MODERATE`. Observe gauge SVG color (`#22C55E` green) vs `RiskBadge` (`MODERATE` amber).
- **Expected Behaviour:**
  - All 14 airlines (`OO`, `EV`, `MQ`, `US`, etc.) and 322 IATA airports should be selectable/enterable.
  - Default `airport_traffic` should be blank/optional (auto-derived by backend from origin baseline + diurnal curve) unless user explicitly enters an override.
  - Because live weather features are not in the trained 32-feature model (`WEATHER_AVAILABLE = False`), weather controls should clearly indicate they are inactive placeholders so users are not misled into thinking weather adjustments alter model inference.
  - `probabilityToColor` should align with backend risk tiers (`>= 0.30` red, `>= 0.15` amber, `< 0.15` green).
- **Actual Behaviour:**
  - Changing weather values changes zero outputs (`0.4724`, `+14.4 min`, identical TreeSHAP).
  - Carriers like `OO` (SkyWest) and hubs like `LGA`, `CLT`, `DTW`, `MSP`, `HNL` cannot be selected in the UI.
  - Default `airport_traffic: 80` overrides the airport baseline for every request (even tiny airports like `ABR`).
  - `28.0%` `MODERATE` displays a bright green gauge; `47.2%` `HIGH` displays an amber gauge next to a red badge (`probabilityToColor` uses `0.70 / 0.40`).
- **Recommended Correction:**
  Support all 14 airlines and 322 airports via backend metadata or full IATA options (`<datalist>` + select/input), leave `airport_traffic` empty/optional by default (`Auto`), disable & badge weather inputs cleanly as unsupported until NOAA integration, update `probabilityToColor` to `0.30 / 0.15`, and display the returned TreeSHAP `feature_contributions` summary cleanly on the prediction result.

---

### BUG-05 — `PredictionService` Fails DOT Code Resolution, Accepts Invalid/Empty Inputs, Emits Duplicate Risk Factors & Raw SHAP Keys
- **Feature/Page Name:** `PredictionService` (`src/api/services/prediction_service.py`, `src/api/schemas.py`, `POST /api/v1/predict`)
- **Severity:** **High**
- **Steps to Reproduce:**
  1. `POST /api/v1/predict` with `{"airline":"AA","origin":"13930","destination":"11298","departure_hour":17,"day_of_week":4,"month":11,"day":20}` vs `ORD -> DFW`.
  2. `POST /api/v1/predict` with `{"airline":"","origin":"","destination":"","departure_hour":10,"day_of_week":1,"month":6}`, or `distance_miles=-100`, `scheduled_duration_minutes=0`, `day=31, month=2`, `date="not-a-date"`.
  3. Inspect `major_risk_factors` and `feature_contributions` across `AA ORD->DFW`, `NK ORD->DFW`, `OO DEN->SLC`, `UA EWR->SFO`.
- **Expected Behaviour:**
  - Numeric DOT codes (`13930`, `11298`) map via `dot_to_iata.json` to `ORD`/`DFW` giving identical prediction `0.2565`.
  - Empty strings, negative/zero distance/duration/traffic, malformed `date`, and impossible calendar dates (`Feb 31`) return HTTP `422`.
  - `major_risk_factors` contains no duplicate strings and distinguishes true rush hours from midday/night hours.
  - All 32 features map cleanly in `feature_display_names`.
  - `dest_hourly_sched_arr` uses destination airport schedule baselines rather than constant `6.1004` for every airport.
- **Actual Behaviour:**
  - `13930 -> 11298` returns `0.2014` (`-5.8 min`) instead of `0.2565` (`-4.2 min`) because DOT IDs miss lookups and encoders.
  - Invalid empty strings, `-100` miles, `0` min duration, `Feb 31`, and `"not-a-date"` all return `200 OK`.
  - `major_risk_factors` outputs duplicate `"Peak departure hour (20:00)"` strings and labels `22:00` or `14:00` as `"Peak departure hour"`.
  - `feature_contributions` leaks raw keys (`airline_hist_flight_count`, `is_holiday`, `month_sin`, `route_hist_flight_count`).
  - `dest_hourly_sched_arr` is hardcoded to `self.mm.global_dep_baseline` (`6.1004`).
- **Recommended Correction:**
  Add DOT-to-IATA normalization in `PredictionService`, strict Pydantic field/model validators (`min_length=2` for IATA, `gt=0` for optional numeric fields, strict date & calendar-day validation), ordered deduplication of `major_risk_factors`, complete 32-feature `feature_display_names` map, and per-airport destination arrival hourly baseline from real 2015 flight data.

---

### BUG-06 — Command Center Departure Times Shifted by Timezone, Row Count Mismatch (`5` vs `"top 6"`), Ignored Filters & Synthetic Aggregates
- **Feature/Page Name:** Command Center (`src/pages/CommandCenter.tsx`, `GET /api/v1/dashboard/overview`, `src/utils/index.ts`)
- **Severity:** **High**
- **Steps to Reproduce:**
  1. Open `/` (`Command Center`) and inspect `HIGH-RISK FLIGHTS` table. Compare `WN2900` (`00:45`) against stored BTS `SCHEDULED_DEPARTURE` (`1915` = `19:15`).
  2. Count rows (`5`) vs panel caption (`"Showing top 6 by delay probability"`). Compare hero header (`0.62`) vs KPI (`0.623`).
  3. Call `GET /api/v1/dashboard/overview?airline=HA`. Result is byte-for-byte identical to unfiltered response.
- **Root Cause & Actual Behaviour:**
  - `data_service.py` formats local BTS scheduled times with trailing `"Z"` (`2015-11-05T19:15:00Z`), and `formatTime()` uses `new Date(iso).toLocaleTimeString()`, adding local OS timezone offset (`+5:30` IST $\to$ `00:45` next day!).
  - `head(5)` returns 5 rows while subtitle says 6; negative delays render as `'—'`; `hourly_traffic` uses `250 * sin(...)`; `congestion_alerts` and `high_risk_flights=412500` are hardcoded; `airline`/`date_from`/`date_to` params are ignored.
- **Recommended Correction:**
  Preserve local scheduled clock time cleanly (`formatTime` parsing `HH:MM` without UTC timezone shift, and remove `"Z"` ambiguity or format consistently), display 6 high-risk flights matching the subtitle (and display signed predicted delays), compute `hourly_traffic`, `delay_trend`, `airline_comparison`, `congestion_alerts`, and `kpis` dynamically from real `completed_flights.parquet` + `cached_flights_5k.parquet` honoring `airline`/`date_from`/`date_to` filters (using `.toFixed(3)` consistently in hero and KPI card).

---

### BUG-07 — Settings `API Base URL` Input Is Non-Functional & Tech Stack Lists Unused `XGBoost`
- **Feature/Page Name:** Settings (`src/pages/Settings.tsx`, `src/services/api.ts`, `src/hooks/useDemo.ts`)
- **Severity:** **Medium**
- **Steps to Reproduce:** Open `/settings`, edit `API Base URL` to `http://localhost:9999/api/v1`, click `Retry`.
- **Actual Behaviour:** `Connection Status` remains `Connected`, `Retry` emits zero requests to `9999`, and `API Base URL` resets upon leaving `/settings`. `ML Models` displays `XGBoost / LightGBM`.
- **Root Cause:** `api.ts` locks `BASE_URL` at module import time and `Settings.tsx` only modifies local component state `apiUrl`.
- **Recommended Correction:** Support runtime base URL configuration in `src/services/api.ts` (persisted via `localStorage` with `Apply & Test` / `Reset` and updating `axios` `defaults.baseURL`), sync `useDemoMode()` cleanly on retry, and update `ML Models` label to `LightGBM (Classifier + L1 Regressor)`.

---

### BUG-08 — Global Topbar Search Input & Notification Bell Are Dead UI Controls
- **Feature/Page Name:** Global Chrome (`src/components/layout/Topbar.tsx`)
- **Severity:** **Medium**
- **Steps to Reproduce:** Type `"WN2900"` or `"ORD"` in Topbar search and press `Enter`; click the Bell icon.
- **Actual Behaviour:** Neither control performs any action (`search` state goes nowhere; Bell button has no handler despite displaying a red indicator dot).
- **Recommended Correction:** Wire Topbar search `Enter` submission to navigate cleanly to `/reports?search=<query>` (which `OperationalReports.tsx` reads from URL query params), and connect the Bell icon to toggle a concise live congestion/status alert popover fetched from dashboard/backend alerts (instead of a dead permanent red dot).

---

### LIM-01 & LIM-02 — Intended Limitations (Confirmed Working as Designed)
- **`Weather Intelligence` (`/weather` & `GET /api/v1/weather`):** Cleanly returns empty lists (`200 OK`) when no live NOAA feed is configured and displays `"LIVE WEATHER TELEMETRY UNAVAILABLE — STATUS: 200 OK — ZERO SYNTHETIC DATA FABRICATED"` with zero console errors. (Fallback mock charts display ONLY when backend is unreachable in Demo Mode.)
- **Chronological Lookup Freeze (`2015-07-31`) & Seasonal `"Fall"` Encoding:** Training split spanned Jan–Jul 2015, so historical rates reflect training history up to `2015-07-31` and `"Fall"` encodes as `-1` (unknown) consistently across validation, test, and live inference. Table pagination serves a 5,000-row stratified Q4 test sample (`cached_flights_5k.parquet`), which should be clearly labeled as `"5,000 Stratified Q4 Sample Flights"` in reports.

---

## Next Step: Phase 5 Repair Plan

1. **Backend (`src/api/`):**
   - `dependencies.py` & `data_service.py`: Load and pre-aggregate genuine 24h airport congestion & delay stats, hourly traffic, monthly trends, carrier comparisons, and DOT-to-IATA translation from `completed_flights.parquet` once at startup (~0.25s); fix `get_flights()` concatenated `flight_number` search (`"WN2900"`), `departure_time` sort, `date_from`/`date_to` filtering; compute real `airport_risk_summary` in `get_reports()`; support `date_from`/`date_to`/`airline` filtering in `get_dashboard_overview()`; expose `/api/v1/metadata` (or carriers + airports list) for complete UI dropdowns.
   - `schemas.py` & `prediction_service.py`: Normalize DOT codes via `dot_to_iata`; validate non-empty carrier/airport codes, valid calendar dates, and positive `distance_miles`/`scheduled_duration_minutes`/`airport_traffic`; complete all 32 `feature_display_names`; deduplicate `major_risk_factors` with accurate time labels; derive per-airport destination arrival hourly baselines (`dest_hourly_sched_arr`).
2. **Frontend (`src/`):**
   - `src/utils/index.ts`: Align `probabilityToColor` to `0.30 / 0.15`; format BTS scheduled `HH:MM` timestamps without browser UTC-timezone distortion.
   - `src/pages/ExplainableAI.tsx`: Connect to real backend flights + `/api/v1/predict` TreeSHAP attributions (plus custom flight lookup/input), fix negative delay formatting, normalize bar widths safely.
   - `src/pages/AirportCongestion.tsx` & `mockData.ts`: Re-fetch `api.getCongestion({ airport: selected })` on selection change, support all hubs in Demo Mode fallback, fix legend names (`Departures`, `Arrivals`).
   - `src/pages/OperationalReports.tsx`: Query backend `/api/v1/reports` with full filter/sort/pagination params (`page`, `page_size`, `search`, `airline`, `origin`, `risk_level`, `sort_by`, `sort_order`), add pagination controls, show signed delays, align probability bar colors, include all 13/14 carriers & airports.
   - `src/pages/FlightPredictions.tsx`: Include all 14 airlines + searchable 322 IATA airports, default `airport_traffic` to blank (`Auto`), disable & clearly label inactive weather inputs, render returned TreeSHAP `feature_contributions`.
   - `src/pages/CommandCenter.tsx`, `Settings.tsx`, `Topbar.tsx`, `src/services/api.ts`: Fix 6-row mismatch & `0.623` display & signed delays on Command Center; wire runtime `API Base URL` persistence + retry in Settings; wire Topbar search $\to$ `/reports?search=...` and notification popover.
3. **Tests:** Add comprehensive regression tests (`tests/test_stage3_2.py`) covering every fixed bug and multi-flight/edge-case scenarios.
