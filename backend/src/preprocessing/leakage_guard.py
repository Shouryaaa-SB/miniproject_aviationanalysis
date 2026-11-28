"""
leakage_guard.py — Data Leakage Prevention Module

This is the most important safety module in the pipeline.
It enforces that ZERO post-departure information enters the feature set.

WHY THIS MATTERS:
-----------------
Data leakage happens when your model accidentally learns from information
that wouldn't be available at prediction time. For example, if the model
sees DEPARTURE_DELAY (the actual delay that happened), it would trivially
predict ARRIVAL_DELAY perfectly — but in production, you don't have
DEPARTURE_DELAY before the flight departs! The model would fail completely.

Rule: "Only use information you would know BEFORE the flight pushes back."
"""

import pandas as pd
import logging

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# COLUMNS TO DROP: Post-departure / actual event information
# ─────────────────────────────────────────────────────────────
LEAKAGE_COLUMNS = [
    # Actual departure information (happens AFTER scheduled departure)
    "DEPARTURE_TIME",       # Actual departure time — unknown before departure
    "DEPARTURE_DELAY",      # Actual departure delay — this CAUSES arrival delay
    "TAXI_OUT",             # Time spent taxiing out — after departure
    "WHEELS_OFF",           # Actual lift-off time — after departure

    # Actual flight information (happens IN THE AIR)
    "ELAPSED_TIME",         # Actual flight duration — only known after landing
    "AIR_TIME",             # Actual airborne time — only known after landing

    # Actual arrival information (happens AFTER landing)
    "WHEELS_ON",            # Actual landing time — after the fact
    "TAXI_IN",              # Time taxiing to gate after landing
    "ARRIVAL_TIME",         # Actual arrival time — this IS what causes the delay

    # Delay breakdown reasons (only logged AFTER the delay occurs)
    "AIR_SYSTEM_DELAY",     # NAS delay breakdown — post-flight
    "SECURITY_DELAY",       # Security delay breakdown — post-flight
    "AIRLINE_DELAY",        # Airline delay breakdown — post-flight
    "LATE_AIRCRAFT_DELAY",  # Late aircraft delay — post-flight
    "WEATHER_DELAY",        # Weather delay breakdown — post-flight

    # Post-event information
    "CANCELLATION_REASON",  # Only known after cancellation decision — post-event
]

# ─────────────────────────────────────────────────────────────
# TARGET COLUMN — never use as a feature
# ─────────────────────────────────────────────────────────────
TARGET_COLUMN = "ARRIVAL_DELAY"

# ─────────────────────────────────────────────────────────────
# COLUMNS TO KEEP (safe pre-departure features)
# ─────────────────────────────────────────────────────────────
SAFE_COLUMNS = [
    "YEAR", "MONTH", "DAY", "DAY_OF_WEEK",
    "AIRLINE", "FLIGHT_NUMBER", "TAIL_NUMBER",
    "ORIGIN_AIRPORT", "DESTINATION_AIRPORT",
    "SCHEDULED_DEPARTURE",   # Scheduled — on the ticket
    "SCHEDULED_TIME",        # Published flight duration
    "DISTANCE",              # Fixed route property
    "SCHEDULED_ARRIVAL",     # Scheduled — on the ticket
    "CANCELLED",             # We need this to separate cancelled flights
    "DIVERTED",              # We need this to separate diverted flights
    TARGET_COLUMN,           # Kept as label ONLY — never as a feature
]


def apply_leakage_guard(df: pd.DataFrame) -> dict:
    """
    Applies the leakage guard to a raw flights DataFrame.

    Returns a dictionary with:
        - 'clean': Non-cancelled, non-diverted flights (ready for ML)
        - 'cancelled': Cancelled flights (for separate analysis)
        - 'diverted': Diverted flights (for separate analysis)
        - 'leakage_columns_dropped': List of columns actually removed
        - 'report': Summary statistics
    """
    original_rows = len(df)
    original_cols = list(df.columns)

    logger.info(f"Leakage guard: Starting with {original_rows:,} rows, {len(original_cols)} columns")

    # ── Step 1: Separate cancelled and diverted flights ──────────
    cancelled_mask = df["CANCELLED"] == 1
    diverted_mask = df["DIVERTED"] == 1

    cancelled_df = df[cancelled_mask].copy()
    diverted_df = df[diverted_mask].copy()
    clean_df = df[~cancelled_mask & ~diverted_mask].copy()

    logger.info(f"  Cancelled flights: {len(cancelled_df):,} ({len(cancelled_df)/original_rows*100:.1f}%)")
    logger.info(f"  Diverted flights:  {len(diverted_df):,} ({len(diverted_df)/original_rows*100:.1f}%)")
    logger.info(f"  Clean flights:     {len(clean_df):,} ({len(clean_df)/original_rows*100:.1f}%)")

    # ── Step 2: Drop leakage columns from clean set ──────────────
    cols_to_drop = [c for c in LEAKAGE_COLUMNS if c in clean_df.columns]
    cols_not_found = [c for c in LEAKAGE_COLUMNS if c not in clean_df.columns]

    clean_df = clean_df.drop(columns=cols_to_drop)

    if cols_not_found:
        logger.warning(f"  These leakage columns were not in the DataFrame: {cols_not_found}")

    logger.info(f"  Dropped {len(cols_to_drop)} leakage columns: {cols_to_drop}")

    # ── Step 3: Verify ARRIVAL_DELAY is present (target variable) ─
    if TARGET_COLUMN not in clean_df.columns:
        raise ValueError(f"CRITICAL: Target column '{TARGET_COLUMN}' is missing from the DataFrame!")

    # ── Step 4: Check for null ARRIVAL_DELAY in clean set ────────
    null_target = clean_df[TARGET_COLUMN].isnull().sum()
    if null_target > 0:
        logger.warning(f"  {null_target:,} rows in clean set have null ARRIVAL_DELAY — these will be excluded from training")

    report = {
        "original_rows": original_rows,
        "cancelled_rows": len(cancelled_df),
        "diverted_rows": len(diverted_df),
        "clean_rows": len(clean_df),
        "clean_rows_with_valid_target": int(clean_df[TARGET_COLUMN].notna().sum()),
        "leakage_columns_dropped": cols_to_drop,
        "leakage_columns_not_found": cols_not_found,
        "remaining_columns": list(clean_df.columns),
    }

    return {
        "clean": clean_df,
        "cancelled": cancelled_df,
        "diverted": diverted_df,
        "report": report,
    }


def verify_no_leakage(feature_df: pd.DataFrame) -> bool:
    """
    Final safety check before model training.
    Call this right before fitting your model to confirm no leakage columns slipped through.
    """
    found_leakage = []
    for col in LEAKAGE_COLUMNS + [TARGET_COLUMN]:
        if col in feature_df.columns:
            found_leakage.append(col)

    if found_leakage:
        raise ValueError(
            f"DATA LEAKAGE DETECTED! These columns must not be in feature set: {found_leakage}"
        )

    logger.info("✅ Leakage check passed — no post-departure information found in feature set.")
    return True
