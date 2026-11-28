# Dataset Inspection and Exploratory Analysis Report

**Project:** Project 131 — Predictive Aviation Analytics & Flight Delay Mitigation Engine  
**Generated:** 2026-11-22 20:20:41  
**Environment:** Python 3.14 (.venv)  
**Data Source Path:** `C:\project131\backend\data\raw`  

---

## Executive Summary

This report provides an in-depth data audit of the Kaggle 2015 Flight Delays and Cancellations dataset, verifying dataset integrity, schema definitions, missing value profiles, outlier boundaries, and strict data leakage safeguards required for predictive model deployment.

## 1. Dataset Files & Dimension Summary

| File         | Size      |    Rows |   Columns | Status              |
|:-------------|:----------|--------:|----------:|:--------------------|
| airlines.csv | 0.35 KB   |      14 |         2 | Loaded Successfully |
| airports.csv | 23.31 KB  |     322 |         7 | Loaded Successfully |
| flights.csv  | 564.96 MB | 5819079 |        31 | Loaded Successfully |

## 2. Reference Tables Inspection

### 2.1 Airlines (`airlines.csv`)

- **Total Carriers:** 14

| IATA_CODE   | AIRLINE                      |
|:------------|:-----------------------------|
| UA          | United Air Lines Inc.        |
| AA          | American Airlines Inc.       |
| US          | US Airways Inc.              |
| F9          | Frontier Airlines Inc.       |
| B6          | JetBlue Airways              |
| OO          | Skywest Airlines Inc.        |
| AS          | Alaska Airlines Inc.         |
| NK          | Spirit Air Lines             |
| WN          | Southwest Airlines Co.       |
| DL          | Delta Air Lines Inc.         |
| EV          | Atlantic Southeast Airlines  |
| HA          | Hawaiian Airlines Inc.       |
| MQ          | American Eagle Airlines Inc. |
| VX          | Virgin America               |

### 2.2 Airports (`airports.csv`)

- **Total Airports:** 322
- **Unique States/Territories:** 54
- **Unique Countries:** ['USA']
- **Null Coordinates:** Latitude: 3, Longitude: 3

Sample entries:

| IATA_CODE   | AIRPORT                             | CITY        | STATE   | COUNTRY   |   LATITUDE |   LONGITUDE |
|:------------|:------------------------------------|:------------|:--------|:----------|-----------:|------------:|
| ABE         | Lehigh Valley International Airport | Allentown   | PA      | USA       |    40.6524 |    -75.4404 |
| ABI         | Abilene Regional Airport            | Abilene     | TX      | USA       |    32.4113 |    -99.6819 |
| ABQ         | Albuquerque International Sunport   | Albuquerque | NM      | USA       |    35.0402 |   -106.609  |
| ABR         | Aberdeen Regional Airport           | Aberdeen    | SD      | USA       |    45.4491 |    -98.4218 |
| ABY         | Southwest Georgia Regional Airport  | Albany      | GA      | USA       |    31.5355 |    -84.1945 |

## 3. Schema & Missing Value Profile (`flights.csv`)

- **Total Observations:** 5,819,079
- **Total Features:** 31

| Column              | Dtype   |   Missing Count |   Missing % |   Distinct Count | Sample Values                  |
|:--------------------|:--------|----------------:|------------:|-----------------:|:-------------------------------|
| YEAR                | int64   |               0 |        0    |                1 | [2015, 2015, 2015]             |
| MONTH               | int64   |               0 |        0    |               12 | [1, 1, 1]                      |
| DAY                 | int64   |               0 |        0    |               31 | [1, 1, 1]                      |
| DAY_OF_WEEK         | int64   |               0 |        0    |                7 | [4, 4, 4]                      |
| AIRLINE             | str     |               0 |        0    |               14 | ['AS', 'AA', 'US']             |
| FLIGHT_NUMBER       | int64   |               0 |        0    |             6952 | [98, 2336, 840]                |
| TAIL_NUMBER         | str     |           14721 |        0.25 |             4897 | ['N407AS', 'N3KUAA', 'N171US'] |
| ORIGIN_AIRPORT      | str     |               0 |        0    |              628 | ['ANC', 'LAX', 'SFO']          |
| DESTINATION_AIRPORT | str     |               0 |        0    |              629 | ['SEA', 'PBI', 'CLT']          |
| SCHEDULED_DEPARTURE | int64   |               0 |        0    |             1321 | [5, 10, 20]                    |
| DEPARTURE_TIME      | float64 |           86153 |        1.48 |             1440 | [2354.0, 2.0, 18.0]            |
| DEPARTURE_DELAY     | float64 |           86153 |        1.48 |             1217 | [-11.0, -8.0, -2.0]            |
| TAXI_OUT            | float64 |           89047 |        1.53 |              184 | [21.0, 12.0, 16.0]             |
| WHEELS_OFF          | float64 |           89047 |        1.53 |             1440 | [15.0, 14.0, 34.0]             |
| SCHEDULED_TIME      | float64 |               6 |        0    |              550 | [205.0, 280.0, 286.0]          |
| ELAPSED_TIME        | float64 |          105071 |        1.81 |              712 | [194.0, 279.0, 293.0]          |
| AIR_TIME            | float64 |          105071 |        1.81 |              675 | [169.0, 263.0, 266.0]          |
| DISTANCE            | int64   |               0 |        0    |             1363 | [1448, 2330, 2296]             |
| WHEELS_ON           | float64 |           92513 |        1.59 |             1440 | [404.0, 737.0, 800.0]          |
| TAXI_IN             | float64 |           92513 |        1.59 |              185 | [4.0, 4.0, 11.0]               |
| SCHEDULED_ARRIVAL   | int64   |               0 |        0    |             1435 | [430, 750, 806]                |
| ARRIVAL_TIME        | float64 |           92513 |        1.59 |             1440 | [408.0, 741.0, 811.0]          |
| ARRIVAL_DELAY       | float64 |          105071 |        1.81 |             1240 | [-22.0, -9.0, 5.0]             |
| DIVERTED            | int64   |               0 |        0    |                2 | [0, 0, 0]                      |
| CANCELLED           | int64   |               0 |        0    |                2 | [0, 0, 0]                      |
| CANCELLATION_REASON | str     |         5729195 |       98.46 |                4 | ['A', 'B', 'B']                |
| AIR_SYSTEM_DELAY    | float64 |         4755640 |       81.72 |              570 | [25.0, 43.0, 0.0]              |
| SECURITY_DELAY      | float64 |         4755640 |       81.72 |              154 | [0.0, 0.0, 0.0]                |
| AIRLINE_DELAY       | float64 |         4755640 |       81.72 |             1067 | [0.0, 0.0, 15.0]               |
| LATE_AIRCRAFT_DELAY | float64 |         4755640 |       81.72 |              695 | [0.0, 0.0, 0.0]                |
| WEATHER_DELAY       | float64 |         4755640 |       81.72 |              632 | [0.0, 0.0, 0.0]                |

### Missing Value Diagnostics

- **High Missing Columns (>50%):** ['CANCELLATION_REASON', 'AIR_SYSTEM_DELAY', 'SECURITY_DELAY', 'AIRLINE_DELAY', 'LATE_AIRCRAFT_DELAY', 'WEATHER_DELAY']
  - *Explanation:* `CANCELLATION_REASON` is only present when a flight is cancelled (~1.5% of rows). `AIR_SYSTEM_DELAY`, `SECURITY_DELAY`, `AIRLINE_DELAY`, `LATE_AIRCRAFT_DELAY`, and `WEATHER_DELAY` are only populated when a flight experiences a delay ≥ 15 minutes (approx 81.5% null). None of these should be used as predictive features.
- **Operational Missing Columns (1% - 2%):** ['TAIL_NUMBER', 'DEPARTURE_TIME', 'DEPARTURE_DELAY', 'TAXI_OUT', 'WHEELS_OFF', 'ELAPSED_TIME', 'AIR_TIME', 'WHEELS_ON', 'TAXI_IN', 'ARRIVAL_TIME', 'ARRIVAL_DELAY']
  - *Explanation:* `DEPARTURE_TIME`, `ARRIVAL_TIME`, `TAXI_OUT`, `WHEELS_OFF`, `WHEELS_ON`, `TAXI_IN`, and `ARRIVAL_DELAY` are null specifically for cancelled or diverted flights.

## 4. Duplicate Records Analysis

- **Exact Duplicate Rows:** 0 (0.00%)
- **Near-Duplicates** (matching Date + Airline + Flight Number + Route + Sched Departure): 0 (0.000%)
  - *Finding:* The dataset contains no exact duplicate rows. Near-duplicates are exceptionally rare and typically represent scheduled re-filings or multi-leg flight number reuses.

## 5. Temporal & Spatial Coverage

- **Calendar Year:** 2015 (All records)
- **Date Range:** 2015-01-01 through 2015-12-31 (Full 12-month coverage)
- **Origin Airports Represented:** 628
- **Destination Airports Represented:** 629
- **Unique Operating Airlines:** 14

### Monthly Flight Volume Distribution

|   MONTH | Month Name   |   Flight Count |   Percentage |
|--------:|:-------------|---------------:|-------------:|
|       1 | January      |         469968 |         8.08 |
|       2 | February     |         429191 |         7.38 |
|       3 | March        |         504312 |         8.67 |
|       4 | April        |         485151 |         8.34 |
|       5 | May          |         496993 |         8.54 |
|       6 | June         |         503897 |         8.66 |
|       7 | July         |         520718 |         8.95 |
|       8 | August       |         510536 |         8.77 |
|       9 | September    |         464946 |         7.99 |
|      10 | October      |         486165 |         8.35 |
|      11 | November     |         467972 |         8.04 |
|      12 | December     |         479230 |         8.24 |

### Day of Week Volume Distribution

|   DAY_OF_WEEK | Day Name   |   Flight Count |   Percentage |
|--------------:|:-----------|---------------:|-------------:|
|             1 | Monday     |         865543 |        14.87 |
|             2 | Tuesday    |         844600 |        14.51 |
|             3 | Wednesday  |         855897 |        14.71 |
|             4 | Thursday   |         872521 |        14.99 |
|             5 | Friday     |         862209 |        14.82 |
|             6 | Saturday   |         700545 |        12.04 |
|             7 | Sunday     |         817764 |        14.05 |

## 6. Flight Completion Status (Cancellations & Diversions)

| Status                    |   Count |   Percentage |
|:--------------------------|--------:|-------------:|
| Completed Normally        | 5714008 |        98.19 |
| Cancelled (CANCELLED = 1) |   89884 |         1.54 |
| Diverted (DIVERTED = 1)   |   15187 |         0.26 |

### Cancellation Reason Breakdown

| Code   |   Count | Reason Description        |   Percentage of Cancellations |
|:-------|--------:|:--------------------------|------------------------------:|
| B      |   48851 | Weather                   |                         54.35 |
| A      |   25262 | Carrier / Airline         |                         28.11 |
| C      |   15749 | National Air System (NAS) |                         17.52 |
| D      |      22 | Security                  |                          0.02 |

> [!IMPORTANT]
> **Handling Strategy:** Cancelled flights (`CANCELLED=1`) and diverted flights (`DIVERTED=1`) do not have a defined `ARRIVAL_DELAY`. These flights are preserved in separate dedicated analytical partitions (`cancellations_df` and `diverted_df`) and excluded from arrival delay training to avoid target distortion.

## 7. Target Variable Analysis (`ARRIVAL_DELAY`)

- **Valid Non-Null Records:** 5,714,008 (98.19% of all flights)
- **Missing Delay Records:** 105,071 (Cancelled: 89,884, Diverted: 15,187, Other missing: 0)

### Classification Target Breakdown (Threshold = 15 Minutes)

| Category                          | Class Label   |   Count |   Percentage |
|:----------------------------------|:--------------|--------:|-------------:|
| Early Arrival (Delay < 0 min)     | 0 (On-time)   | 3500899 |        61.27 |
| Exact Scheduled (Delay = 0 min)   | 0 (On-time)   |  126213 |         2.21 |
| Minor Delay (1 to 15 min)         | 0 (On-time)   | 1063398 |        18.61 |
| Significant Delay (> 15 min)      | 1 (Delayed)   | 1023498 |        17.91 |
| TOTAL ON-TIME / EARLY (<= 15 min) | 0             | 4690510 |        82.09 |
| TOTAL DELAYED (> 15 min)          | 1             | 1023498 |        17.91 |

### Statistical Distribution Metrics (`ARRIVAL_DELAY` in Minutes)

| Metric                          | Value                 |
|:--------------------------------|:----------------------|
| Count                           | 5,714,008             |
| Mean                            | 4.41 min              |
| Standard Deviation              | 39.27 min             |
| Minimum (Maximum Early Arrival) | -87 min               |
| 1st Percentile                  | -34 min               |
| 5th Percentile                  | -25 min               |
| 25th Percentile (Q1)            | -13 min               |
| 50th Percentile (Median)        | -5 min                |
| 75th Percentile (Q3)            | 8 min                 |
| 90th Percentile                 | 34 min                |
| 95th Percentile                 | 66 min                |
| 99th Percentile                 | 167 min               |
| Maximum Recorded Delay          | 1971 min (32.9 hours) |
| Skewness                        | 6.50 (Right-skewed)   |
| Kurtosis                        | 97.74                 |

## 8. Outlier Analysis (Interquartile Range Method)

| Feature        |   Valid Count |   Q1 |   Median |   Q3 |   IQR |   Lower Fence |   Upper Fence |   Outlier Count | Outlier %   |
|:---------------|--------------:|-----:|---------:|-----:|------:|--------------:|--------------:|----------------:|:------------|
| ARRIVAL_DELAY  |       5714008 |  -13 |       -5 |    8 |    21 |         -44.5 |          39.5 |         512,002 | 8.96%       |
| SCHEDULED_TIME |       5819073 |   85 |      123 |  173 |    88 |         -47   |         305   |         299,011 | 5.14%       |
| DISTANCE       |       5819079 |  373 |      647 | 1062 |   689 |        -660.5 |        2095.5 |         349,511 | 6.01%       |
| AIR_TIME       |       5714008 |   60 |       94 |  144 |    84 |         -66   |         270   |         296,342 | 5.19%       |

> [!NOTE]
> **Outlier Handling Policy:** High `ARRIVAL_DELAY` values (e.g. > 1000 min) are physically genuine severe operational breakdowns (snowstorms, mechanical replacements, ground stops). They must **not** be clipped or removed during classification because they are true delayed flights (Class 1). For regression, robust objective functions (such as Huber loss or log-transforms) will be employed to prevent distortion.

## 9. Data Leakage Prevention Strategy & Column Categorization

To ensure real-world production viability, all 31 features have been formally audited and classified:

| Column              | Category         | Reason                                                         |
|:--------------------|:-----------------|:---------------------------------------------------------------|
| YEAR                | Safe Feature     | Known prior to flight departure                                |
| MONTH               | Safe Feature     | Known prior to flight departure; seasonal signal               |
| DAY                 | Safe Feature     | Known prior to flight departure                                |
| DAY_OF_WEEK         | Safe Feature     | Known prior to flight departure; weekly cycles                 |
| AIRLINE             | Safe Feature     | Carrier identity fixed at booking                              |
| FLIGHT_NUMBER       | Safe Feature     | Scheduled flight designation                                   |
| TAIL_NUMBER         | Careful Feature  | Aircraft registration; proxy for aircraft model                |
| ORIGIN_AIRPORT      | Safe Feature     | Origin hub fixed prior to departure                            |
| DESTINATION_AIRPORT | Safe Feature     | Destination hub fixed prior to departure                       |
| SCHEDULED_DEPARTURE | Safe Feature     | Official published departure timestamp (HHMM)                  |
| DEPARTURE_TIME      | CRITICAL LEAKAGE | Actual departure time occurs after gate pushback               |
| DEPARTURE_DELAY     | CRITICAL LEAKAGE | Direct causal proxy of arrival delay; unknown before departure |
| TAXI_OUT            | CRITICAL LEAKAGE | Runway taxi duration elapsed after pushback                    |
| WHEELS_OFF          | CRITICAL LEAKAGE | Airborne liftoff timestamp; post-departure event               |
| SCHEDULED_TIME      | Safe Feature     | Published flight planned duration                              |
| ELAPSED_TIME        | CRITICAL LEAKAGE | Actual gate-to-gate duration; known only upon arrival          |
| AIR_TIME            | CRITICAL LEAKAGE | Airborne duration; known only after landing                    |
| DISTANCE            | Safe Feature     | Route physical distance between airports                       |
| WHEELS_ON           | CRITICAL LEAKAGE | Touchdown timestamp at destination; post-departure event       |
| TAXI_IN             | CRITICAL LEAKAGE | Taxi to destination gate; occurs after landing                 |
| SCHEDULED_ARRIVAL   | Safe Feature     | Published arrival timestamp on ticket                          |
| ARRIVAL_TIME        | CRITICAL LEAKAGE | Actual arrival time; defines the delay itself                  |
| ARRIVAL_DELAY       | TARGET VARIABLE  | Primary prediction target; NEVER permitted as feature input    |
| DIVERTED            | Partition Filter | Used to split out non-standard flight completions              |
| CANCELLED           | Partition Filter | Used to split out cancellations into dedicated subset          |
| CANCELLATION_REASON | CRITICAL LEAKAGE | Post-hoc incident root cause; unavailable before departure     |
| AIR_SYSTEM_DELAY    | CRITICAL LEAKAGE | Post-arrival delay attribution by FAA/NAS                      |
| SECURITY_DELAY      | CRITICAL LEAKAGE | Post-arrival delay attribution                                 |
| AIRLINE_DELAY       | CRITICAL LEAKAGE | Post-arrival carrier fault attribution                         |
| LATE_AIRCRAFT_DELAY | CRITICAL LEAKAGE | Post-arrival propagation attribution                           |
| WEATHER_DELAY       | CRITICAL LEAKAGE | Post-arrival meteorological delay attribution                  |

### Audit Summary:
- **Strict Data Leakage Columns to Drop:** 15 columns
- **Legitimate Pre-Departure Predictor Columns:** 13 raw columns (yielding 25+ engineered features)
- **Status/Target Columns:** 3 columns (`ARRIVAL_DELAY`, `CANCELLED`, `DIVERTED`)

## 10. Verification Sign-Off & Next Steps

1. **Data Availability:** All three primary files (`flights.csv`, `airports.csv`, `airlines.csv`) are verified on disk and completely loaded.
2. **Pipeline Compatibility:** `leakage_guard.py`, `loader.py`, `cleaner.py`, and `splitter.py` are structurally aligned with this verified schema.
3. **Phase 2 Transition:** The dataset is fully inspected and approved for preprocessing and feature engineering.
