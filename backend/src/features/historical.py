"""
historical.py — Leakage-Safe Historical Statistics Feature Module (Stage 2.3)
Generates strictly past-only expanding statistics for:
  - Airline (AIRLINE)
  - Origin Airport (ORIGIN_AIRPORT)
  - Destination Airport (DESTINATION_AIRPORT)
  - Route (ORIGIN_AIRPORT + '_' + DESTINATION_AIRPORT)

Strict Temporal Axioms Enforced:
  1. For any flight departing on calendar date D, statistics use ONLY completed flight
     outcomes from calendar dates strictly prior to D (d < D).
  2. Outcomes from date D itself are NEVER included (shifted by 1 calendar day).
  3. Outcomes from future dates (d > D) are NEVER included.
  4. January 1 (and cold-start records) uses a neutral domain benchmark prior:
       - Prior delay rate p0 = 0.20 (Standard FAA 80% on-time / 20% delay benchmark)
       - Prior mean delay mu0 = 0.0 minutes (Scheduled on-time expectation)
     This avoids using any future information or full-year 0.1791 target data.
  5. Empirical Bayes smoothing balances historical observations with the prior:
       smoothed_rate = (cum_delayed + m * p0) / (cum_count + m)
       smoothed_mean = (cum_delay_sum + m * mu0) / (cum_count + m)
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Tuple

logger = logging.getLogger(__name__)

# Neutral Domain Priors (Independent of 2015 full-year target distribution)
PRIOR_DELAY_RATE = 0.20       # Domain standard 20% delay baseline
PRIOR_MEAN_DELAY = 0.0        # Neutral on-time baseline (0 minutes)

ENTITY_CONFIGS = [
    ("AIRLINE", "airline", 20),
    ("ORIGIN_AIRPORT", "origin", 20),
    ("DESTINATION_AIRPORT", "dest", 20),
    ("route", "route", 10),
]


def build_historical_lookups(
    completed_df: pd.DataFrame,
    lookups_dir: Path
) -> Dict[str, pd.DataFrame]:
    """
    Builds full-year daily expanding cumulative lookup tables for all 4 entity levels.
    Saves lookup tables to lookups_dir.
    """
    lookups_dir = Path(lookups_dir)
    lookups_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Compiling daily expanding historical statistics across 2015...")

    df = completed_df.copy()
    if "date" not in df.columns:
        df["date"] = pd.to_datetime(df[["YEAR", "MONTH", "DAY"]])
    if "route" not in df.columns:
        df["route"] = df["ORIGIN_AIRPORT"].astype(str) + "_" + df["DESTINATION_AIRPORT"].astype(str)

    all_dates = pd.date_range("2015-01-01", "2015-12-31")
    lookups = {}

    for col_name, prefix, m in ENTITY_CONFIGS:
        logger.info(f"  Building expanding history for {prefix} (entity: '{col_name}', smoothing m={m})...")

        # 1. Daily outcome aggregation
        daily = df.groupby([col_name, "date"], observed=True).agg(
            daily_count=("delay_binary", "count"),
            daily_delayed=("delay_binary", "sum"),
            daily_delay_sum=("delay_minutes", "sum")
        ).reset_index()

        # 2. Reindex across all entities and all 365 calendar days
        unique_entities = daily[col_name].unique()
        idx = pd.MultiIndex.from_product([unique_entities, all_dates], names=[col_name, "date"])
        grid = daily.set_index([col_name, "date"]).reindex(idx, fill_value=0).reset_index()

        # 3. Grouped cumulative sum strictly shifted by 1 calendar day
        # For date D, cumsum up to D minus daily outcome for D equals sum over d < D
        grid = grid.sort_values([col_name, "date"])
        cum_cnt = grid.groupby(col_name)["daily_count"].cumsum() - grid["daily_count"]
        cum_del = grid.groupby(col_name)["daily_delayed"].cumsum() - grid["daily_delayed"]
        cum_sum = grid.groupby(col_name)["daily_delay_sum"].cumsum() - grid["daily_delay_sum"]

        # 4. Empirical Bayes smoothing
        grid[f"{prefix}_hist_flight_count"] = cum_cnt.astype(np.int32)
        grid[f"{prefix}_hist_delay_rate"] = (
            (cum_del + m * PRIOR_DELAY_RATE) / (cum_cnt + m)
        ).astype(np.float32)
        grid[f"{prefix}_hist_mean_delay"] = (
            (cum_sum + m * PRIOR_MEAN_DELAY) / (cum_cnt + m)
        ).astype(np.float32)

        keep_cols = [
            col_name, "date",
            f"{prefix}_hist_flight_count",
            f"{prefix}_hist_delay_rate",
            f"{prefix}_hist_mean_delay"
        ]
        lookup_table = grid[keep_cols].copy()

        # Save lookup artifact
        out_path = lookups_dir / f"{prefix}_daily_history.parquet"
        lookup_table.to_parquet(out_path, index=False, engine="pyarrow", compression="snappy")
        logger.info(f"    Saved: {out_path.name} ({len(lookup_table):,} rows, {out_path.stat().st_size / (1024*1024):.2f} MB)")

        lookups[prefix] = lookup_table

    return lookups


def add_historical_features(
    df: pd.DataFrame,
    lookups: Dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """
    Joins historical statistics onto a flight DataFrame matching on (entity, date).
    Unseen entities or cold-start records receive the neutral prior (p0=0.20, mu0=0.0, count=0).
    """
    res = df.copy()
    if "date" not in res.columns:
        res["date"] = pd.to_datetime(res[["YEAR", "MONTH", "DAY"]])
    if "route" not in res.columns:
        res["route"] = res["ORIGIN_AIRPORT"].astype(str) + "_" + res["DESTINATION_AIRPORT"].astype(str)

    for col_name, prefix, _ in ENTITY_CONFIGS:
        lookup_table = lookups[prefix]
        res = res.merge(lookup_table, on=[col_name, "date"], how="left")

        # Fallback imputation for unseen entities
        res[f"{prefix}_hist_flight_count"] = res[f"{prefix}_hist_flight_count"].fillna(0).astype(np.int32)
        res[f"{prefix}_hist_delay_rate"] = res[f"{prefix}_hist_delay_rate"].fillna(PRIOR_DELAY_RATE).astype(np.float32)
        res[f"{prefix}_hist_mean_delay"] = res[f"{prefix}_hist_mean_delay"].fillna(PRIOR_MEAN_DELAY).astype(np.float32)

    logger.debug("Joined all 12 historical delay features successfully.")
    return res
