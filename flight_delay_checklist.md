# FlightSense — Contributor Operational Verification Checklist

> Independent documentation sample added for repository collaboration. Not imported by application code.

Use this lightweight checklist when testing or reviewing the **FlightSense** platform (**Predict Smarter. Fly Better.**):

## 1. Dashboard & Congestion Checks
- Open **Command Center** (`/`) and confirm KPI summary metrics render cleanly.
- Test **Carrier Filter** on **Command Center** across multiple airlines (`AA`, `DL`, `UA`, `WN`).
- Visit **Airport Congestion** (`/congestion`), switch between major U.S. hubs (`ATL`, `ORD`, `DFW`), and inspect 24-hour volume curves.

## 2. Prediction & Explainability Checks
- On **Flight Predictions** (`/predictions`), verify validation prevents identical `Origin` and `Destination` airport codes.
- Submit valid route parameters and verify calibrated delay probability, risk tier (`LOW` / `MODERATE` / `HIGH`), signed delay estimate, and **TreeSHAP** drivers appear.
- Visit **Explainable AI** (`/explainability`) and run a custom scenario (`Explain Scenario`) to inspect feature contributions.

## 3. Telemetry & Reporting Integrity
- Confirm **Weather Intelligence** (`/weather`) truthfully reports when live external weather telemetry is unconfigured without fabricating records.
- On **Operational Reports** (`/reports`), test search, filters, pagination, and `Export CSV` (`flightsense_report.csv`).
