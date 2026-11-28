"""
traffic.py — Scheduled Airport Congestion Feature Engineering Module (Stage 2.3)
Computes airport congestion features derived EXCLUSIVELY from published schedules:
  - origin_hourly_sched_dep: Count of flights scheduled to depart from origin in the same hour
  - dest_hourly_sched_arr: Count of flights scheduled to arrive at dest in the same hour
  - origin_congestion_ratio: origin_hourly_sched_dep / origin_baseline_hourly_dep

Strict Leakage Safeguard:
  Congestion baselines are computed STRICTLY from the Training period (Jan 1 - Jul 31).
  Validation and Test sets evaluate congestion against this frozen training baseline.
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Tuple

logger = logging.getLogger(__name__)


def compute_training_congestion_baseline(
    train_df: pd.DataFrame,
    lookups_dir: Path
) -> Tuple[pd.DataFrame, float]:
    """
    Computes origin airport baseline departure density strictly using the training partition.
    Returns:
      (baseline_df, global_mean_hourly_dep)
    """
    lookups_dir = Path(lookups_dir)
    lookups_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Computing origin airport congestion baselines from training data...")

    dep_hour = (train_df["SCHEDULED_DEPARTURE"] // 100).clip(0, 23).astype(np.int8)

    # Compute hourly scheduled departure counts per (origin, date, hour)
    hourly_counts = (
        train_df.assign(departure_hour=dep_hour)
        .groupby(["ORIGIN_AIRPORT", "YEAR", "MONTH", "DAY", "departure_hour"], observed=True)
        .size()
        .reset_index(name="hourly_deps")
    )

    # Average scheduled departures per active hour per origin airport in training period
    baseline = (
        hourly_counts.groupby("ORIGIN_AIRPORT", observed=True)["hourly_deps"]
        .mean()
        .reset_index(name="origin_baseline_hourly_dep")
    )
    baseline["origin_baseline_hourly_dep"] = baseline["origin_baseline_hourly_dep"].astype(np.float32)

    global_mean = float(hourly_counts["hourly_deps"].mean())

    # Save baseline artifact
    baseline_path = lookups_dir / "origin_congestion_baseline.parquet"
    baseline.to_parquet(baseline_path, index=False, engine="pyarrow", compression="snappy")
    logger.info(f"Saved origin congestion baseline to {baseline_path} (global mean: {global_mean:.2f} deps/hr)")

    return baseline, global_mean


def add_congestion_features(
    df: pd.DataFrame,
    baseline_df: pd.DataFrame,
    global_mean_hourly_dep: float
) -> pd.DataFrame:
    """
    Adds scheduled congestion features:
      - origin_hourly_sched_dep
      - dest_hourly_sched_arr
      - origin_congestion_ratio
    """
    res = df.copy()

    dep_hour = (res["SCHEDULED_DEPARTURE"] // 100).clip(0, 23).astype(np.int8)
    arr_hour = (res["SCHEDULED_ARRIVAL"] // 100).clip(0, 23).astype(np.int8)

    # 1. Origin scheduled departures in same (date, hour) window
    res["origin_hourly_sched_dep"] = (
        res.assign(departure_hour=dep_hour)
        .groupby(["ORIGIN_AIRPORT", "YEAR", "MONTH", "DAY", "departure_hour"], observed=True)["ORIGIN_AIRPORT"]
        .transform("count")
        .astype(np.int16)
    )

    # 2. Destination scheduled arrivals in same (date, hour) window
    res["dest_hourly_sched_arr"] = (
        res.assign(arrival_hour=arr_hour)
        .groupby(["DESTINATION_AIRPORT", "YEAR", "MONTH", "DAY", "arrival_hour"], observed=True)["DESTINATION_AIRPORT"]
        .transform("count")
        .astype(np.int16)
    )

    # 3. Origin congestion ratio against training baseline
    res = res.merge(baseline_df, on="ORIGIN_AIRPORT", how="left")
    res["origin_baseline_hourly_dep"] = res["origin_baseline_hourly_dep"].fillna(global_mean_hourly_dep).astype(np.float32)

    res["origin_congestion_ratio"] = (
        res["origin_hourly_sched_dep"].to_numpy() / res["origin_baseline_hourly_dep"].to_numpy()
    ).astype(np.float32)

    # Drop intermediate column
    res = res.drop(columns=["origin_baseline_hourly_dep"])

    logger.debug("Added 3 congestion features (origin_hourly_sched_dep, dest_hourly_sched_arr, origin_congestion_ratio).")
    return res
