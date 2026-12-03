"""
test_stage2_2.py — Automated Invariant & Assertion Test Suite for Stage 2.2
Tests:
- Input completed_flights.parquet immutability
- Existence and valid format of train.parquet, val.parquet, test.parquet
- Disjointness: all records belong to exactly one split
- Completeness: no records missing or duplicated (sum equals 5,714,008)
- Exact calendar date bounds for Train (Jan 1 – Jul 31), Val (Aug 1 – Sep 30), Test (Oct 1 – Dec 31)
- Strict chronological monotonicity: max(Train) < min(Val) and max(Val) < min(Test)
- Full retention of targets (delay_binary, delay_minutes) with zero nulls
- Full retention of identical 18-column leakage-free schema
"""

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(BACKEND_DIR))

import pytest
import pandas as pd
import numpy as np

PROCESSED_DIR = BACKEND_DIR / "data" / "processed"

from src.preprocessing.leakage_guard import LEAKAGE_COLUMNS
from conftest import require_dataset_files


@pytest.fixture(scope="module")
def completed_flights_data():
    """Loads completed_flights.parquet, which is required at runtime."""
    completed_path = PROCESSED_DIR / "completed_flights.parquet"
    assert completed_path.exists(), f"Missing {completed_path}"
    completed_df = pd.read_parquet(completed_path)
    return {
        "completed": completed_df,
        "completed_path": completed_path,
    }


@pytest.fixture(scope="module")
def split_data(completed_flights_data):
    """Loads all three split parquets alongside completed_flights.parquet when splits exist."""
    train_path = PROCESSED_DIR / "train.parquet"
    val_path = PROCESSED_DIR / "val.parquet"
    test_path = PROCESSED_DIR / "test.parquet"

    require_dataset_files(
        [train_path, val_path, test_path],
        "Excluded Stage 2.2 chronological split dataset(s) unavailable",
    )

    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)
    test_df = pd.read_parquet(test_path)

    return {
        "completed": completed_flights_data["completed"],
        "train": train_df,
        "val": val_df,
        "test": test_df,
        "completed_path": completed_flights_data["completed_path"],
        "train_path": train_path,
        "val_path": val_path,
        "test_path": test_path,
    }


def test_completed_flights_unmodified(completed_flights_data):
    """Verify source completed_flights.parquet has exactly 5,714,008 rows."""
    completed = completed_flights_data["completed"]
    assert len(completed) == 5714008, f"completed_flights modified! Expected 5,714,008 rows, got {len(completed):,}"


def test_row_count_conservation(split_data):
    """Verify total row count across splits equals 5,714,008 exactly."""
    n_train = len(split_data["train"])
    n_val = len(split_data["val"])
    n_test = len(split_data["test"])

    total = n_train + n_val + n_test
    assert total == 5714008, f"Row conservation failed! Sum: {total:,} != 5,714,008"

    # Verify actual empirical counts
    assert n_train == 3332937, f"Train count mismatch: {n_train:,}"
    assert n_val == 966109, f"Val count mismatch: {n_val:,}"
    assert n_test == 1414962, f"Test count mismatch: {n_test:,}"


def test_all_records_belong_to_exactly_one_split(split_data):
    """Verify complete disjointness by checking month sets."""
    train_months = set(split_data["train"]["MONTH"].unique())
    val_months = set(split_data["val"]["MONTH"].unique())
    test_months = set(split_data["test"]["MONTH"].unique())

    assert train_months == {1, 2, 3, 4, 5, 6, 7}, f"Unexpected train months: {train_months}"
    assert val_months == {8, 9}, f"Unexpected val months: {val_months}"
    assert test_months == {10, 11, 12}, f"Unexpected test months: {test_months}"

    assert len(train_months.intersection(val_months)) == 0, "Train and Val share months!"
    assert len(val_months.intersection(test_months)) == 0, "Val and Test share months!"
    assert len(train_months.intersection(test_months)) == 0, "Train and Test share months!"


def test_training_date_bounds_within_jan_jul(split_data):
    """Verify Train date range is strictly 2015-01-01 to 2015-07-31."""
    train = split_data["train"]
    dates = pd.to_datetime(train[["YEAR", "MONTH", "DAY"]])

    assert dates.min() == pd.Timestamp("2015-01-01"), f"Train min date: {dates.min()}"
    assert dates.max() == pd.Timestamp("2015-07-31"), f"Train max date: {dates.max()}"


def test_val_date_bounds_within_aug_sep(split_data):
    """Verify Validation date range is strictly 2015-08-01 to 2015-09-30."""
    val = split_data["val"]
    dates = pd.to_datetime(val[["YEAR", "MONTH", "DAY"]])

    assert dates.min() == pd.Timestamp("2015-08-01"), f"Val min date: {dates.min()}"
    assert dates.max() == pd.Timestamp("2015-09-30"), f"Val max date: {dates.max()}"


def test_test_date_bounds_within_oct_dec(split_data):
    """Verify Test date range is strictly 2015-10-01 to 2015-12-31."""
    test = split_data["test"]
    dates = pd.to_datetime(test[["YEAR", "MONTH", "DAY"]])

    assert dates.min() == pd.Timestamp("2015-10-01"), f"Test min date: {dates.min()}"
    assert dates.max() == pd.Timestamp("2015-12-31"), f"Test max date: {dates.max()}"


def test_strict_temporal_monotonicity(split_data):
    """Verify no temporal leakage across split boundaries."""
    train_dates = pd.to_datetime(split_data["train"][["YEAR", "MONTH", "DAY"]])
    val_dates = pd.to_datetime(split_data["val"][["YEAR", "MONTH", "DAY"]])
    test_dates = pd.to_datetime(split_data["test"][["YEAR", "MONTH", "DAY"]])

    assert train_dates.max() < val_dates.min(), "Train max date >= Val min date!"
    assert val_dates.max() < test_dates.min(), "Val max date >= Test min date!"


def test_targets_and_columns_retained(split_data):
    """Verify targets and columns are preserved identically across all splits."""
    completed_cols = list(split_data["completed"].columns)

    for name in ["train", "val", "test"]:
        df = split_data[name]
        assert list(df.columns) == completed_cols, f"Column mismatch in {name}!"
        assert "delay_binary" in df.columns, f"delay_binary missing in {name}!"
        assert "delay_minutes" in df.columns, f"delay_minutes missing in {name}!"
        assert df["delay_binary"].isnull().sum() == 0, f"Nulls in delay_binary in {name}!"
        assert df["delay_minutes"].isnull().sum() == 0, f"Nulls in delay_minutes in {name}!"
        assert set(df["delay_binary"].unique()).issubset({0, 1}), f"Invalid binary labels in {name}!"


def test_no_leakage_columns_in_splits(split_data):
    """Verify none of the 15 leakage columns appear in any split."""
    for name in ["train", "val", "test"]:
        df_cols = set(split_data[name].columns)
        leaks = [c for c in LEAKAGE_COLUMNS if c in df_cols]
        assert len(leaks) == 0, f"Found leakage columns in {name}: {leaks}"


def test_parquet_file_sizes_and_compression(split_data):
    """Verify files are efficiently serialized and compressed."""
    train_mb = split_data["train_path"].stat().st_size / (1024 * 1024)
    val_mb = split_data["val_path"].stat().st_size / (1024 * 1024)
    test_mb = split_data["test_path"].stat().st_size / (1024 * 1024)

    assert 25 <= train_mb <= 60, f"train.parquet unexpected size: {train_mb:.2f} MB"
    assert 5 <= val_mb <= 20, f"val.parquet unexpected size: {val_mb:.2f} MB"
    assert 10 <= test_mb <= 30, f"test.parquet unexpected size: {test_mb:.2f} MB"
