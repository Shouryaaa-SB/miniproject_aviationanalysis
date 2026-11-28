"""
temporal.py — Temporal Feature Engineering Module (Stage 2.3)
Generates leakage-safe temporal features derived exclusively from published scheduled times:
  - departure_hour: Scheduled departure hour (0–23)
  - day_of_week: Day of week (1=Monday ... 7=Sunday)
  - is_weekend: Binary flag for Saturday / Sunday
  - month: Scheduled departure month (1–12)
  - season: Categorical season (Winter, Spring, Summer, Fall)
  - hour_sin, hour_cos: Cyclic hour transforms preserving 23:00-to-00:00 continuity
  - month_sin, month_cos: Cyclic month transforms preserving seasonality
  - is_holiday: Official US Federal Holiday indicator (2015 calendar)
  - is_near_holiday: Indicator for +-2 days surrounding major holidays (travel surges)
"""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

# ── Documented Official US Federal Holidays in 2015 ──────────────────────────
# Sources: Office of Personnel Management (OPM) 2015 Federal Holidays Schedule
# Assumptions:
#   - Fixed date holidays (New Year's Day, Independence Day, Veterans Day, Christmas Day)
#   - Floating Monday holidays (MLK Day, Presidents' Day, Memorial Day, Labor Day, Columbus Day)
#   - Fourth Thursday Thanksgiving and observed holiday dates
#   - Near-holiday window captures +/- 2 calendar days of major aviation demand surges
US_HOLIDAYS_2015 = {
    (1, 1),   # New Year's Day
    (1, 19),  # Birthday of Martin Luther King, Jr.
    (2, 16),  # Washington's Birthday (Presidents' Day)
    (5, 25),  # Memorial Day
    (7, 3),   # Independence Day (Observed)
    (7, 4),   # Independence Day
    (9, 7),   # Labor Day
    (10, 12), # Columbus Day
    (11, 11), # Veterans Day
    (11, 26), # Thanksgiving Day
    (11, 27), # Day after Thanksgiving (Black Friday air travel)
    (12, 24), # Christmas Eve
    (12, 25), # Christmas Day
    (12, 31), # New Year's Eve
}

HOLIDAY_MMDD = {m * 100 + d for m, d in US_HOLIDAYS_2015}

NEAR_HOLIDAY_MMDD = set()
for m, d in US_HOLIDAYS_2015:
    for offset in [-2, -1, 0, 1, 2]:
        NEAR_HOLIDAY_MMDD.add(m * 100 + (d + offset))

SEASON_MAP = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Fall", 10: "Fall", 11: "Fall"
}


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes all specified temporal features in a strictly vectorized manner.
    Input must contain: 'SCHEDULED_DEPARTURE', 'DAY_OF_WEEK', 'MONTH', 'DAY'.
    """
    res = df.copy()

    # 1. Scheduled departure hour (0 to 23)
    res["departure_hour"] = (res["SCHEDULED_DEPARTURE"] // 100).clip(0, 23).astype(np.int8)

    # 2. Day of week & weekend indicator
    res["day_of_week"] = res["DAY_OF_WEEK"].astype(np.int8)
    res["is_weekend"] = res["day_of_week"].isin([6, 7]).astype(np.int8)

    # 3. Month & Season
    res["month"] = res["MONTH"].astype(np.int8)
    res["season"] = res["month"].map(SEASON_MAP).astype("category")

    # 4. Cyclic Hour (24-hour cycle)
    res["hour_sin"] = np.sin(2.0 * np.pi * res["departure_hour"].to_numpy() / 24.0).astype(np.float32)
    res["hour_cos"] = np.cos(2.0 * np.pi * res["departure_hour"].to_numpy() / 24.0).astype(np.float32)

    # 5. Cyclic Month (12-month cycle, normalized 0 to 11)
    res["month_sin"] = np.sin(2.0 * np.pi * (res["month"].to_numpy() - 1) / 12.0).astype(np.float32)
    res["month_cos"] = np.cos(2.0 * np.pi * (res["month"].to_numpy() - 1) / 12.0).astype(np.float32)

    # 6. US Federal Holidays (vectorized integer lookup)
    mmdd = res["month"].astype(np.int32) * 100 + res["DAY"].astype(np.int32)
    res["is_holiday"] = mmdd.isin(HOLIDAY_MMDD).astype(np.int8)
    res["is_near_holiday"] = mmdd.isin(NEAR_HOLIDAY_MMDD).astype(np.int8)

    logger.debug(f"Added 11 temporal features to DataFrame.")
    return res
