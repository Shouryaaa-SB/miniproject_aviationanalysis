"""
test_stage2_1.py — Automated Invariant & Assertion Test Suite for Stage 2.1
Tests:
- Raw file immutability and existence
- Exact row count conservation across status partitions
- Separation of completed, cancelled, and diverted flights
- Target variable creation, domains, and exact distribution counts
- Negative delay preservation (-87 min early arrivals)
- Extreme delay preservation (1,971 min max delays)
- Complete exclusion of post-departure data leakage columns
"""

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(BACKEND_DIR))

import pytest
import pandas as pd
import numpy as np

RAW_DIR = BACKEND_DIR / "data" / "raw"
PROCESSED_DIR = BACKEND_DIR / "data" / "processed"

from src.preprocessing.leakage_guard import LEAKAGE_COLUMNS
from conftest import require_dataset_files


@pytest.fixture(scope="module")
def completed_data():
    """Loads completed_flights.parquet, which is required at runtime."""
    completed_path = PROCESSED_DIR / "completed_flights.parquet"
    assert completed_path.exists(), f"Missing {completed_path}"
    completed_df = pd.read_parquet(completed_path)

    return {
        "completed": completed_df,
        "completed_path": completed_path,
    }


@pytest.fixture(scope="module")
def processed_data(completed_data):
    """Loads all three Stage 2.1 status partition parquets when intermediate splits exist."""
    cancelled_path = PROCESSED_DIR / "cancellations.parquet"
    diverted_path = PROCESSED_DIR / "diverted.parquet"

    require_dataset_files(
        [cancelled_path, diverted_path],
        "Excluded Stage 2.1 intermediate partition file(s) unavailable",
    )

    cancelled_df = pd.read_parquet(cancelled_path)
    diverted_df = pd.read_parquet(diverted_path)

    return {
        "completed": completed_data["completed"],
        "cancelled": cancelled_df,
        "diverted": diverted_df,
        "completed_path": completed_data["completed_path"],
        "cancelled_path": cancelled_path,
        "diverted_path": diverted_path,
    }


def test_raw_files_unmodified():
    """Verify raw CSV files exist and have exact expected byte sizes."""
    raw_flights = RAW_DIR / "flights.csv"
    raw_airports = RAW_DIR / "airports.csv"
    raw_airlines = RAW_DIR / "airlines.csv"

    assert raw_airports.exists(), "airports.csv is missing!"
    assert raw_airlines.exists(), "airlines.csv is missing!"
    assert raw_airports.stat().st_size == 23867, f"airports.csv modified! Size: {raw_airports.stat().st_size}"
    assert raw_airlines.stat().st_size == 359, f"airlines.csv modified! Size: {raw_airlines.stat().st_size}"

    require_dataset_files(
        [raw_flights],
        "Excluded raw Kaggle dataset unavailable",
    )
    assert raw_flights.stat().st_size == 592406591, f"flights.csv modified! Size: {raw_flights.stat().st_size}"


def test_row_count_conservation(processed_data):
    """Verify strict row conservation across the three status partitions."""
    n_completed = len(processed_data["completed"])
    n_cancelled = len(processed_data["cancelled"])
    n_diverted = len(processed_data["diverted"])

    assert n_completed == 5714008, f"Expected 5,714,008 completed rows, got {n_completed:,}"
    assert n_cancelled == 89884, f"Expected 89,884 cancelled rows, got {n_cancelled:,}"
    assert n_diverted == 15187, f"Expected 15,187 diverted rows, got {n_diverted:,}"

    total = n_completed + n_cancelled + n_diverted
    assert total == 5819079, f"Expected total 5,819,079 rows, got {total:,}"


def test_flight_completion_isolation(processed_data):
    """Verify completed flights contain NO cancelled or diverted records."""
    completed = processed_data["completed"]
    cancelled = processed_data["cancelled"]
    diverted = processed_data["diverted"]

    assert (completed["CANCELLED"] == 0).all(), "Found cancelled flights in completed partition!"
    assert (completed["DIVERTED"] == 0).all(), "Found diverted flights in completed partition!"
    assert (cancelled["CANCELLED"] == 1).all(), "Found non-cancelled flights in cancelled partition!"
    assert (diverted["DIVERTED"] == 1).all(), "Found non-diverted flights in diverted partition!"


def test_target_variables_integrity(completed_data):
    """Verify target variables exist with zero nulls."""
    completed = completed_data["completed"]

    assert "delay_binary" in completed.columns, "delay_binary target column missing!"
    assert "delay_minutes" in completed.columns, "delay_minutes target column missing!"
    assert "ARRIVAL_DELAY" in completed.columns, "ARRIVAL_DELAY column missing!"

    assert completed["delay_binary"].isnull().sum() == 0, "Found nulls in delay_binary!"
    assert completed["delay_minutes"].isnull().sum() == 0, "Found nulls in delay_minutes!"
    assert completed["ARRIVAL_DELAY"].isnull().sum() == 0, "Found nulls in ARRIVAL_DELAY!"

    assert set(completed["delay_binary"].unique()) == {0, 1}, "delay_binary has values other than 0 and 1!"


def test_classification_target_distribution(completed_data):
    """Verify exact count of Class 1 (delay > 15) and Class 0 (delay <= 15)."""
    completed = completed_data["completed"]
    pos = int((completed["delay_binary"] == 1).sum())
    neg = int((completed["delay_binary"] == 0).sum())

    assert pos == 1023498, f"Expected 1,023,498 delayed flights (>15m), got {pos:,}"
    assert neg == 4690510, f"Expected 4,690,510 on-time/early flights (<=15m), got {neg:,}"
    assert pos + neg == 5714008


def test_regression_target_properties(completed_data):
    """Verify negative delays and extreme delay bounds are fully preserved."""
    completed = completed_data["completed"]
    delays = completed["delay_minutes"]

    # Negative early arrivals
    early = int((delays < 0).sum())
    assert early == 3500899, f"Expected 3,500,899 early flights, got {early:,}"

    # Exact on-time
    exact = int((delays == 0).sum())
    assert exact == 126213, f"Expected 126,213 exact on-time flights, got {exact:,}"

    # Minor acceptable delays
    minor = int(((delays > 0) & (delays <= 15)).sum())
    assert minor == 1063398, f"Expected 1,063,398 minor delay flights, got {minor:,}"

    # Extreme boundaries
    assert float(delays.min()) == -87.0, f"Expected min delay -87.0 min, got {delays.min()}"
    assert float(delays.max()) == 1971.0, f"Expected max delay 1971.0 min, got {delays.max()}"


def test_leakage_columns_quarantined(completed_data):
    """Verify all 15 post-departure leakage columns are strictly dropped from completed flights."""
    completed_cols = set(completed_data["completed"].columns)

    leaks_found = [c for c in LEAKAGE_COLUMNS if c in completed_cols]
    assert len(leaks_found) == 0, f"CRITICAL: Found post-departure leakage columns in completed flights: {leaks_found}"


def test_scheduled_time_and_tail_number_integrity(completed_data):
    """Verify zero missing scheduled durations or tail numbers in completed flights."""
    completed = completed_data["completed"]

    assert completed["SCHEDULED_TIME"].isnull().sum() == 0, "Found null SCHEDULED_TIME in completed flights!"
    assert completed["TAIL_NUMBER"].isnull().sum() == 0, "Found null TAIL_NUMBER in completed flights!"


def test_parquet_file_sizes_efficient(completed_data):
    """Verify processed Parquet files are created and efficiently compressed."""
    completed_size_mb = completed_data["completed_path"].stat().st_size / (1024 * 1024)
    assert 30 <= completed_size_mb <= 150, f"completed_flights.parquet unexpected size: {completed_size_mb:.2f} MB"

    cancelled_path = PROCESSED_DIR / "cancellations.parquet"
    diverted_path = PROCESSED_DIR / "diverted.parquet"
    require_dataset_files(
        [cancelled_path, diverted_path],
        "Excluded Stage 2.1 intermediate partition file(s) unavailable",
    )

    cancelled_size_mb = cancelled_path.stat().st_size / (1024 * 1024)
    diverted_size_mb = diverted_path.stat().st_size / (1024 * 1024)

    # Parquet files should be significantly smaller than raw CSV (~565 MB)
    assert 0.5 <= cancelled_size_mb <= 10.0, f"cancellations.parquet unexpected size: {cancelled_size_mb:.2f} MB"
    assert 0.1 <= diverted_size_mb <= 5.0, f"diverted.parquet unexpected size: {diverted_size_mb:.2f} MB"
