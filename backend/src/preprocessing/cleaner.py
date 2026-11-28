"""
cleaner.py — Data Cleaning & Partitioning Module (Stage 2.1)
Handles:
- Loading raw flights data with strict immutability checks on raw files
- Correctly partitioning into completed, cancelled, and diverted flights
- Creating classification (delay_binary) and regression (delay_minutes) targets
- Preserving genuine negative arrival delays (early arrivals) and extreme delays
- Quarantining post-departure data leakage columns from completed flights
- Saving clean Parquet files to data/processed/
- Automated assertions and invariant validations
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Tuple

logger = logging.getLogger(__name__)

# Default directories
BACKEND_DIR = Path(__file__).parent.parent.parent.resolve()
DEFAULT_RAW_DIR = BACKEND_DIR / "data" / "raw"
DEFAULT_PROCESSED_DIR = BACKEND_DIR / "data" / "processed"

# Import loader and leakage guard definitions
from src.preprocessing.loader import load_flights
from src.preprocessing.leakage_guard import LEAKAGE_COLUMNS, SAFE_COLUMNS


# ─────────────────────────────────────────────────────────────
# 1. STATUS PARTITIONING
# ─────────────────────────────────────────────────────────────

def partition_by_status(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Separates flights by operational outcome:
      - completed_df: CANCELLED == 0 and DIVERTED == 0 (Arrival delay modelling set)
      - cancelled_df: CANCELLED == 1 (Analytical set for cancellations)
      - diverted_df:  DIVERTED == 1 (Analytical set for diversions)

    Verifies strict row count conservation:
      len(completed) + len(cancelled) + len(diverted) == len(df)
    """
    total_rows = len(df)
    logger.info(f"Partitioning {total_rows:,} total flights by completion status...")

    cancelled_mask = df["CANCELLED"] == 1
    diverted_mask = df["DIVERTED"] == 1

    cancelled_df = df[cancelled_mask].copy()
    diverted_df = df[diverted_mask].copy()
    completed_df = df[~cancelled_mask & ~diverted_mask].copy()

    # Invariant assertions
    assert len(completed_df) + len(cancelled_df) + len(diverted_df) == total_rows, (
        f"Row count mismatch! Total: {total_rows:,}, "
        f"Sum of parts: {len(completed_df) + len(cancelled_df) + len(diverted_df):,}"
    )
    assert (completed_df["CANCELLED"] == 0).all(), "Found cancelled flights in completed partition!"
    assert (completed_df["DIVERTED"] == 0).all(), "Found diverted flights in completed partition!"
    assert (cancelled_df["CANCELLED"] == 1).all(), "Found non-cancelled flights in cancelled partition!"
    assert (diverted_df["DIVERTED"] == 1).all(), "Found non-diverted flights in diverted partition!"

    logger.info(f"  Completed flights:   {len(completed_df):,} ({len(completed_df)/total_rows*100:.2f}%)")
    logger.info(f"  Cancelled flights:   {len(cancelled_df):,} ({len(cancelled_df)/total_rows*100:.2f}%)")
    logger.info(f"  Diverted flights:    {len(diverted_df):,} ({len(diverted_df)/total_rows*100:.2f}%)")

    return completed_df, cancelled_df, diverted_df


# ─────────────────────────────────────────────────────────────
# 2. TARGET CREATION & VALIDATION
# ─────────────────────────────────────────────────────────────

def create_targets(completed_df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates dual prediction targets from ARRIVAL_DELAY:
      - delay_binary: 1 if ARRIVAL_DELAY > 15, else 0 (Class 0 includes negatives & 0..15 min)
      - delay_minutes: float32 ARRIVAL_DELAY, preserving negative and extreme delay values

    Asserts:
      - 0 null values in ARRIVAL_DELAY
      - Preserves verified negative delays down to -87 min
      - Preserves verified extreme delays up to 1,971 min
    """
    df = completed_df.copy()

    null_delay = int(df["ARRIVAL_DELAY"].isnull().sum())
    assert null_delay == 0, (
        f"Integrity Error: Found {null_delay} null ARRIVAL_DELAY rows in completed flights!"
    )

    # Classification Target (1 = Delay > 15 min, 0 = Delay <= 15 min)
    df["delay_binary"] = (df["ARRIVAL_DELAY"] > 15).astype(np.int8)

    # Regression Target (Exact minutes, preserving negatives and extremes)
    df["delay_minutes"] = df["ARRIVAL_DELAY"].astype(np.float32)

    # Distribution checks
    pos_count = int((df["delay_binary"] == 1).sum())
    neg_count = int((df["delay_binary"] == 0).sum())
    early_count = int((df["delay_minutes"] < 0).sum())
    exact_count = int((df["delay_minutes"] == 0).sum())
    minor_count = int(((df["delay_minutes"] > 0) & (df["delay_minutes"] <= 15)).sum())

    min_delay = float(df["delay_minutes"].min())
    max_delay = float(df["delay_minutes"].max())

    logger.info(f"Target variable verification:")
    logger.info(f"  delay_binary = 1 (>15 min delay):   {pos_count:,} ({pos_count/len(df)*100:.2f}%)")
    logger.info(f"  delay_binary = 0 (on-time / early):  {neg_count:,} ({neg_count/len(df)*100:.2f}%)")
    logger.info(f"    - Early arrivals (delay < 0):      {early_count:,} ({early_count/len(df)*100:.2f}%)")
    logger.info(f"    - Exactly on schedule (delay = 0): {exact_count:,} ({exact_count/len(df)*100:.2f}%)")
    logger.info(f"    - Minor delay (1 to 15 min):       {minor_count:,} ({minor_count/len(df)*100:.2f}%)")
    logger.info(f"  delay_minutes domain: [{min_delay:.0f} min, {max_delay:.0f} min]")

    # Exact expected invariant assertions based on Kaggle 2015 dataset
    assert pos_count == 1023498, f"Expected 1,023,498 delayed flights, got {pos_count:,}"
    assert neg_count == 4690510, f"Expected 4,690,510 on-time flights, got {neg_count:,}"
    assert early_count == 3500899, f"Expected 3,500,899 early flights, got {early_count:,}"
    assert min_delay == -87.0, f"Expected min delay of -87.0 min, got {min_delay}"
    assert max_delay == 1971.0, f"Expected max delay of 1971.0 min, got {max_delay}"

    return df


# ─────────────────────────────────────────────────────────────
# 3. LEAKAGE QUARANTINE
# ─────────────────────────────────────────────────────────────

def quarantine_leakage_columns(completed_df: pd.DataFrame) -> pd.DataFrame:
    """
    Drops all post-departure and actual outcome columns from the completed flights
    modelling dataset, leaving only safe pre-departure features and target variables.
    """
    df = completed_df.copy()
    cols_to_drop = [c for c in LEAKAGE_COLUMNS if c in df.columns]

    df = df.drop(columns=cols_to_drop)
    logger.info(f"Quarantined and dropped {len(cols_to_drop)} post-departure leakage columns from completed flights:")
    logger.info(f"  {cols_to_drop}")

    return df


# ─────────────────────────────────────────────────────────────
# 4. STAGE 2.1 ORCHESTRATION PIPELINE
# ─────────────────────────────────────────────────────────────

def run_stage2_1(
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_dir: Path = DEFAULT_PROCESSED_DIR
) -> Dict[str, any]:
    """
    Executes the full Stage 2.1 pipeline:
      1. Verifies raw CSV files exist and records their file metadata.
      2. Loads raw flights data with memory downcasting.
      3. Partitions into completed, cancelled, and diverted flights.
      4. Creates dual targets (delay_binary, delay_minutes) on completed flights.
      5. Quarantines post-departure leakage columns from completed flights.
      6. Saves Parquet stores:
           - completed_flights.parquet
           - cancellations.parquet
           - diverted.parquet
      7. Re-verifies that raw CSV files remain 100% unaltered.
      8. Returns execution summary report.
    """
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Raw file integrity snapshot before processing
    raw_files = ["flights.csv", "airports.csv", "airlines.csv"]
    raw_snapshot_before = {}
    for f in raw_files:
        fp = raw_dir / f
        assert fp.exists(), f"Raw file missing: {fp}"
        raw_snapshot_before[f] = {
            "size": fp.stat().st_size,
            "mtime": fp.stat().st_mtime
        }

    # 2. Load raw flights
    logger.info("=" * 65)
    logger.info("Executing Stage 2.1: Data Preprocessing & Partitioning")
    logger.info("=" * 65)
    raw_df = load_flights(raw_dir)
    total_raw_rows = len(raw_df)

    # 3. Partition by completion status
    completed_df, cancelled_df, diverted_df = partition_by_status(raw_df)

    # 4. Create targets on completed flights
    completed_df = create_targets(completed_df)

    # 5. Quarantine post-departure leakage on completed flights
    clean_completed_df = quarantine_leakage_columns(completed_df)

    # 6. Save Parquet files
    logger.info("\nSaving processed Parquet datasets (PyArrow + Snappy)...")
    completed_parquet_path = output_dir / "completed_flights.parquet"
    cancelled_parquet_path = output_dir / "cancellations.parquet"
    diverted_parquet_path = output_dir / "diverted.parquet"

    clean_completed_df.to_parquet(completed_parquet_path, index=False, engine="pyarrow", compression="snappy")
    logger.info(f"  Saved: {completed_parquet_path.name} ({completed_parquet_path.stat().st_size / (1024*1024):.2f} MB, {len(clean_completed_df):,} rows)")

    cancelled_df.to_parquet(cancelled_parquet_path, index=False, engine="pyarrow", compression="snappy")
    logger.info(f"  Saved: {cancelled_parquet_path.name} ({cancelled_parquet_path.stat().st_size / (1024*1024):.2f} MB, {len(cancelled_df):,} rows)")

    diverted_df.to_parquet(diverted_parquet_path, index=False, engine="pyarrow", compression="snappy")
    logger.info(f"  Saved: {diverted_parquet_path.name} ({diverted_parquet_path.stat().st_size / (1024*1024):.2f} MB, {len(diverted_df):,} rows)")

    # 7. Immutability verification: raw CSV files must not have changed
    for f in raw_files:
        fp = raw_dir / f
        current_size = fp.stat().st_size
        current_mtime = fp.stat().st_mtime
        assert current_size == raw_snapshot_before[f]["size"], (
            f"CRITICAL ERROR: Raw file size changed for {f}! Original: {raw_snapshot_before[f]['size']}, Current: {current_size}"
        )
        assert current_mtime == raw_snapshot_before[f]["mtime"], (
            f"CRITICAL ERROR: Raw file modification time changed for {f}!"
        )

    logger.info("\n[PASS] Verified raw CSV files remain 100% unaltered.")

    summary = {
        "total_raw_rows": total_raw_rows,
        "completed_rows": len(clean_completed_df),
        "cancelled_rows": len(cancelled_df),
        "diverted_rows": len(diverted_df),
        "class_1_delayed_rows": int((clean_completed_df["delay_binary"] == 1).sum()),
        "class_0_ontime_rows": int((clean_completed_df["delay_binary"] == 0).sum()),
        "early_arrival_rows": int((clean_completed_df["delay_minutes"] < 0).sum()),
        "min_delay_minutes": float(clean_completed_df["delay_minutes"].min()),
        "max_delay_minutes": float(clean_completed_df["delay_minutes"].max()),
        "completed_columns": list(clean_completed_df.columns),
        "completed_parquet_size_mb": round(completed_parquet_path.stat().st_size / (1024*1024), 2),
        "cancelled_parquet_size_mb": round(cancelled_parquet_path.stat().st_size / (1024*1024), 2),
        "diverted_parquet_size_mb": round(diverted_parquet_path.stat().st_size / (1024*1024), 2),
    }

    logger.info("=" * 65)
    logger.info("Stage 2.1 Complete: All Parquet stores successfully generated & verified.")
    logger.info("=" * 65)

    return summary


# ─────────────────────────────────────────────────────────────
# Helper EDA & Audit Utilities
# ─────────────────────────────────────────────────────────────

def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    total_rows = len(df)
    report = pd.DataFrame({
        "column": df.columns,
        "missing_count": df.isnull().sum().values,
        "missing_pct": (df.isnull().sum().values / total_rows * 100).round(2),
        "dtype": [str(df[c].dtype) for c in df.columns],
    })
    return report.sort_values("missing_count", ascending=False).reset_index(drop=True)


def detect_duplicates(df: pd.DataFrame) -> dict:
    exact_dupes = df.duplicated().sum()
    id_cols = ["AIRLINE", "FLIGHT_NUMBER", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "YEAR", "MONTH", "DAY"]
    id_cols_present = [c for c in id_cols if c in df.columns]
    near_dupes = df.duplicated(subset=id_cols_present).sum() if id_cols_present else 0
    return {
        "exact_duplicates": int(exact_dupes),
        "near_duplicates": int(near_dupes),
        "id_columns_used": id_cols_present,
    }


def outlier_report(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    records = []
    for col in numeric_cols:
        series = df[col].dropna()
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_count = ((series < lower) | (series > upper)).sum()
        records.append({
            "column": col,
            "min": series.min(),
            "q1": q1,
            "median": series.median(),
            "q3": q3,
            "max": series.max(),
            "iqr_lower_fence": lower,
            "iqr_upper_fence": upper,
            "outlier_count": outlier_count,
            "outlier_pct": round(outlier_count / len(series) * 100, 2),
        })
    return pd.DataFrame(records).sort_values("outlier_count", ascending=False)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_stage2_1()
