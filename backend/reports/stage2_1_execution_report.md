# Stage 2.1 Execution & Verification Report: Data Cleaning & Status Partitioning

**Project:** Project 131 — Predictive Aviation Analytics & Flight Delay Mitigation Engine  
**Execution Date:** 2026-11-22  
**Environment:** Python 3.14.8 (`.venv`)  
**Stage:** 2.1 (Data Cleaning, Status Separation, Target Creation, Parquet Serialization)  
**Status:** Completed & 100% Passed Automated Invariant Test Suite  

---

## 1. Execution Summary

Stage 2.1 has been executed according to the approved Phase 2 Implementation Plan. The raw dataset (5,819,079 rows) was cleanly loaded with memory-downcasted data types, partitioned into three isolated flight completion categories, enriched with dual prediction targets on completed flights, stripped of post-departure data leakage columns, and saved to compressed Apache Parquet stores.

```
RAW DATASET: 5,819,079 Rows (564.96 MB CSV)
  │
  ├──► cancellations.parquet:    89,884 rows (1.54%)  [1.08 MB Parquet]
  ├──► diverted.parquet:         15,187 rows (0.26%)  [0.38 MB Parquet]
  └──► completed_flights.parquet: 5,714,008 rows (98.19%) [70.50 MB Parquet]
         ├── delay_binary (0 / 1)
         ├── delay_minutes (float32)
         └── 15 post-departure leakage columns dropped
```

---

## 2. Partitioning & Row Count Conservation

| Dataset Partition | Row Count | % of Raw Data | Storage File | File Size | Memory Footprint in RAM |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Raw Input Dataset** | **5,819,079** | 100.00% | `data/raw/flights.csv` | 564.96 MB | ~1,344 MB |
| **Completed Flights** | **5,714,008** | 98.19% | `data/processed/completed_flights.parquet` | 70.50 MB | ~390 MB |
| **Cancelled Flights** | **89,884** | 1.54% | `data/processed/cancellations.parquet` | 1.08 MB | ~18 MB |
| **Diverted Flights** | **15,187** | 0.26% | `data/processed/diverted.parquet` | 0.38 MB | ~3 MB |

**Exact Conservation Invariant:**
$$\text{Completed } (5,714,008) + \text{Cancelled } (89,884) + \text{Diverted } (15,187) = 5,819,079 \quad \mathbf{[PASS]}$$

---

## 3. Target Variable Distribution (`completed_flights.parquet`)

### A. Classification Target (`delay_binary`)
- **Definition:** $1$ if $\text{ARRIVAL\_DELAY} > 15$ minutes, $0$ if $\text{ARRIVAL\_DELAY} \le 15$ minutes.
- **Class 0 (On-Time / Acceptable / Early):** **4,690,510 flights (82.09%)**
  - Early arrivals ($\text{delay} < 0$): **3,500,899 flights (61.27%)**
  - Exactly on schedule ($\text{delay} = 0$): **126,213 flights (2.21%)**
  - Minor acceptable delay ($1 \le \text{delay} \le 15$ min): **1,063,398 flights (18.61%)**
- **Class 1 (Delayed $> 15$ min):** **1,023,498 flights (17.91%)**
- **Null Target Values:** **0 (0.00%)**

### B. Regression Target (`delay_minutes`)
- **Definition:** Exact continuous delay in minutes (`float32`), preserving real-world physical values.
- **Domain:** $[-87.0\text{ min}, +1971.0\text{ min}]$
- **Mean:** $+4.41\text{ minutes}$
- **Median:** $-5.00\text{ minutes}$
- **Early Arrivals Preserved:** Exactly 3,500,899 negative values preserved down to $-87$ minutes.
- **Extreme Delays Preserved:** Severe delays up to 1,971 minutes preserved.

---

## 4. Leakage Quarantine Audit

All 15 post-departure leakage columns were dropped from `completed_flights.parquet`:
- `DEPARTURE_TIME`, `DEPARTURE_DELAY`, `TAXI_OUT`, `WHEELS_OFF`, `ELAPSED_TIME`, `AIR_TIME`, `WHEELS_ON`, `TAXI_IN`, `ARRIVAL_TIME`, `AIR_SYSTEM_DELAY`, `SECURITY_DELAY`, `AIRLINE_DELAY`, `LATE_AIRCRAFT_DELAY`, `WEATHER_DELAY`, `CANCELLATION_REASON`.

The remaining columns in `completed_flights.parquet` (18 columns) are:
1. `YEAR` (int16)
2. `MONTH` (int8)
3. `DAY` (int8)
4. `DAY_OF_WEEK` (int8)
5. `AIRLINE` (category)
6. `FLIGHT_NUMBER` (int32)
7. `TAIL_NUMBER` (object)
8. `ORIGIN_AIRPORT` (object)
9. `DESTINATION_AIRPORT` (object)
10. `SCHEDULED_DEPARTURE` (int16)
11. `SCHEDULED_TIME` (float32)
12. `DISTANCE` (int16)
13. `SCHEDULED_ARRIVAL` (int16)
14. `ARRIVAL_DELAY` (float32 - reference target)
15. `DIVERTED` (int8)
16. `CANCELLED` (int8)
17. `delay_binary` (int8 - classification target)
18. `delay_minutes` (float32 - regression target)

---

## 5. Raw File Immutability Verification

All three raw files in `C:\project131\backend\data\raw\` were verified before and after execution:

| Raw File | File Size (Bytes) | Integrity Status |
| :--- | :--- | :--- |
| `flights.csv` | 592,406,591 | **Unaltered** |
| `airports.csv` | 23,867 | **Unaltered** |
| `airlines.csv` | 359 | **Unaltered** |

---

## 6. Automated Assertion Test Suite Results (`pytest`)

A dedicated test suite (`tests/test_stage2_1.py`) was executed:

```
platform win32 -- Python 3.14.8, pytest-9.2.0, pluggy-1.7.0
rootdir: C:\project131\backend
collected 9 items

tests/test_stage2_1.py::test_raw_files_unmodified                      PASSED [ 11%]
tests/test_stage2_1.py::test_row_count_conservation                    PASSED [ 22%]
tests/test_stage2_1.py::test_flight_completion_isolation               PASSED [ 33%]
tests/test_stage2_1.py::test_target_variables_integrity                PASSED [ 44%]
tests/test_stage2_1.py::test_classification_target_distribution        PASSED [ 55%]
tests/test_stage2_1.py::test_regression_target_properties              PASSED [ 66%]
tests/test_stage2_1.py::test_leakage_columns_quarantined               PASSED [ 77%]
tests/test_stage2_1.py::test_scheduled_time_and_tail_number_integrity PASSED [ 88%]
tests/test_stage2_1.py::test_parquet_file_sizes_efficient              PASSED [100%]

============================== 9 passed in 1.71s ==============================
```

All 9 assertions passed with zero warnings or errors.
