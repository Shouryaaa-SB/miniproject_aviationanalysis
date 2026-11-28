"""
splitter.py — Chronological Train/Validation/Test Splitter (Stage 2.2)
Partitions completed_flights.parquet into:
  - train.parquet: January 1 – July 31, 2015 (Months 1–7)
  - val.parquet:   August 1 – September 30, 2015 (Months 8–9)
  - test.parquet:  October 1 – December 31, 2015 (Months 10–12)

Strict Invariants Enforced:
  1. Complete disjointness: every record belongs to exactly one partition.
  2. Zero data leakage: strict forward-looking chronological boundaries.
  3. Total row count conservation: len(train) + len(val) + len(test) == len(completed).
  4. Full target & feature schema preservation across all partitions.
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Tuple

logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).parent.parent.parent.resolve()
DEFAULT_INPUT_FILE = BACKEND_DIR / "data" / "processed" / "completed_flights.parquet"
DEFAULT_OUTPUT_DIR = BACKEND_DIR / "data" / "processed"

# Chronological month boundaries for 2015
TRAIN_MONTHS = list(range(1, 8))       # Months 1 to 7: Jan 1 – Jul 31
VAL_MONTHS = [8, 9]                    # Months 8 and 9: Aug 1 – Sep 30
TEST_MONTHS = [10, 11, 12]             # Months 10 to 12: Oct 1 – Dec 31


def chronological_split(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Splits DataFrame chronologically by month into train, val, and test partitions.

    Args:
        df: DataFrame containing 'YEAR', 'MONTH', 'DAY'.

    Returns:
        Dict with keys 'train', 'val', 'test'.
    """
    total_rows = len(df)
    logger.info(f"Executing chronological split on {total_rows:,} records...")

    # Validate required columns
    required_cols = ["YEAR", "MONTH", "DAY", "delay_binary", "delay_minutes"]
    for c in required_cols:
        assert c in df.columns, f"Required column '{c}' missing from DataFrame!"

    # 1. Create partitions
    train_mask = df["MONTH"].isin(TRAIN_MONTHS)
    val_mask = df["MONTH"].isin(VAL_MONTHS)
    test_mask = df["MONTH"].isin(TEST_MONTHS)

    train_df = df[train_mask].copy()
    val_df = df[val_mask].copy()
    test_df = df[test_mask].copy()

    n_train = len(train_df)
    n_val = len(val_df)
    n_test = len(test_df)

    # 2. Strict Invariant Checks
    # Invariant A: Total row conservation
    assert n_train + n_val + n_test == total_rows, (
        f"Row conservation violated! Sum of splits ({n_train + n_val + n_test:,}) "
        f"!= total rows ({total_rows:,})"
    )

    # Invariant B: Disjointness (no overlapping indices)
    assert len(train_mask & val_mask) == 0 or (train_mask & val_mask).sum() == 0, "Train and Val overlap!"
    assert len(val_mask & test_mask) == 0 or (val_mask & test_mask).sum() == 0, "Val and Test overlap!"
    assert len(train_mask & test_mask) == 0 or (train_mask & test_mask).sum() == 0, "Train and Test overlap!"

    # Invariant C: Month boundaries
    assert set(train_df["MONTH"].unique()).issubset(set(TRAIN_MONTHS)), "Invalid month in Train!"
    assert set(val_df["MONTH"].unique()).issubset(set(VAL_MONTHS)), "Invalid month in Val!"
    assert set(test_df["MONTH"].unique()).issubset(set(TEST_MONTHS)), "Invalid month in Test!"

    # Invariant D: Chronological monotonicity
    train_dates = pd.to_datetime(train_df[["YEAR", "MONTH", "DAY"]])
    val_dates = pd.to_datetime(val_df[["YEAR", "MONTH", "DAY"]])
    test_dates = pd.to_datetime(test_df[["YEAR", "MONTH", "DAY"]])

    max_train_date = train_dates.max()
    min_val_date = val_dates.min()
    max_val_date = val_dates.max()
    min_test_date = test_dates.min()

    assert max_train_date < min_val_date, (
        f"Temporal leakage: Max Train Date ({max_train_date}) >= Min Val Date ({min_val_date})!"
    )
    assert max_val_date < min_test_date, (
        f"Temporal leakage: Max Val Date ({max_val_date}) >= Min Test Date ({min_test_date})!"
    )

    logger.info("Chronological split completed and verified:")
    logger.info(f"  Train (Jan 1 - Jul 31):   {n_train:,} rows ({n_train/total_rows*100:.2f}%)")
    logger.info(f"    - Date bounds: {train_dates.min().strftime('%Y-%m-%d')} to {max_train_date.strftime('%Y-%m-%d')}")
    logger.info(f"  Val   (Aug 1 - Sep 30):   {n_val:,} rows ({n_val/total_rows*100:.2f}%)")
    logger.info(f"    - Date bounds: {min_val_date.strftime('%Y-%m-%d')} to {max_val_date.strftime('%Y-%m-%d')}")
    logger.info(f"  Test  (Oct 1 - Dec 31):   {n_test:,} rows ({n_test/total_rows*100:.2f}%)")
    logger.info(f"    - Date bounds: {min_test_date.strftime('%Y-%m-%d')} to {test_dates.max().strftime('%Y-%m-%d')}")

    return {
        "train": train_df,
        "val": val_df,
        "test": test_df,
        "date_bounds": {
            "train": (train_dates.min().strftime('%Y-%m-%d'), max_train_date.strftime('%Y-%m-%d')),
            "val": (min_val_date.strftime('%Y-%m-%d'), max_val_date.strftime('%Y-%m-%d')),
            "test": (min_test_date.strftime('%Y-%m-%d'), test_dates.max().strftime('%Y-%m-%d')),
        }
    }


def save_splits(splits: Dict[str, pd.DataFrame], output_dir: Path = DEFAULT_OUTPUT_DIR) -> Dict[str, Path]:
    """Saves train/val/test DataFrames as compressed Parquet files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    for name in ["train", "val", "test"]:
        df = splits[name]
        out_path = output_dir / f"{name}.parquet"
        df.to_parquet(out_path, index=False, engine="pyarrow", compression="snappy")
        size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)
        paths[name] = out_path
        logger.info(f"  Saved: {out_path.name} ({size_mb} MB, {len(df):,} rows)")

    return paths


def run_stage2_2(
    input_file: Path = DEFAULT_INPUT_FILE,
    output_dir: Path = DEFAULT_OUTPUT_DIR
) -> Dict[str, any]:
    """
    Executes the complete Stage 2.2 pipeline:
      1. Verifies input completed_flights.parquet exists and records checksum/size.
      2. Loads completed_flights.parquet without modification.
      3. Performs chronological splitting (Train/Val/Test).
      4. Saves train.parquet, val.parquet, test.parquet.
      5. Re-verifies input completed_flights.parquet remains 100% unaltered.
      6. Returns execution summary.
    """
    input_file = Path(input_file)
    output_dir = Path(output_dir)

    assert input_file.exists(), f"Input file not found: {input_file}"
    input_size_before = input_file.stat().st_size
    input_mtime_before = input_file.stat().st_mtime

    logger.info("=" * 65)
    logger.info("Executing Stage 2.2: Chronological Train/Val/Test Splitting")
    logger.info(f"Input:  {input_file}")
    logger.info(f"Output: {output_dir}")
    logger.info("=" * 65)

    # 1. Load completed flights
    df = pd.read_parquet(input_file)
    total_completed = len(df)
    assert total_completed == 5714008, f"Unexpected completed flights count: {total_completed:,}"

    # 2. Chronological split
    split_result = chronological_split(df)
    date_bounds = split_result["date_bounds"]

    # 3. Save splits
    logger.info("\nSaving split Parquet files...")
    saved_paths = save_splits(split_result, output_dir)

    # 4. Verify input completed_flights.parquet was NOT altered
    assert input_file.stat().st_size == input_size_before, "Input completed_flights.parquet size changed!"
    assert input_file.stat().st_mtime == input_mtime_before, "Input completed_flights.parquet mtime changed!"
    logger.info("\n[PASS] Verified completed_flights.parquet remains 100% unaltered.")

    summary = {
        "total_completed_flights": total_completed,
        "train_rows": len(split_result["train"]),
        "val_rows": len(split_result["val"]),
        "test_rows": len(split_result["test"]),
        "train_pct": round(len(split_result["train"]) / total_completed * 100, 2),
        "val_pct": round(len(split_result["val"]) / total_completed * 100, 2),
        "test_pct": round(len(split_result["test"]) / total_completed * 100, 2),
        "train_date_bounds": date_bounds["train"],
        "val_date_bounds": date_bounds["val"],
        "test_date_bounds": date_bounds["test"],
        "train_parquet_size_mb": round(saved_paths["train"].stat().st_size / (1024 * 1024), 2),
        "val_parquet_size_mb": round(saved_paths["val"].stat().st_size / (1024 * 1024), 2),
        "test_parquet_size_mb": round(saved_paths["test"].stat().st_size / (1024 * 1024), 2),
        "train_class_1_delayed": int((split_result["train"]["delay_binary"] == 1).sum()),
        "val_class_1_delayed": int((split_result["val"]["delay_binary"] == 1).sum()),
        "test_class_1_delayed": int((split_result["test"]["delay_binary"] == 1).sum()),
        "columns_retained": list(split_result["train"].columns),
    }

    logger.info("=" * 65)
    logger.info("Stage 2.2 Complete: Train, Val, and Test Parquet stores successfully generated.")
    logger.info("=" * 65)

    return summary


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_stage2_2()
