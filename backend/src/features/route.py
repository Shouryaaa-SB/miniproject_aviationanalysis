"""
route.py — Route Kinetics Feature Engineering Module (Stage 2.3)
Generates physical route features derived from published flight schedules:
  - distance_miles: Route distance in nautical/statute miles
  - scheduled_duration_minutes: Published scheduled gate-to-gate duration
  - scheduled_speed_mph: Calculated scheduled cruise speed proxy
"""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


def add_route_features(df: pd.DataFrame, default_speed_mph: float = 350.0) -> pd.DataFrame:
    """
    Computes route geometry and kinetics features.
    Handles zero, negative, or invalid durations safely by imputing with median speed.
    """
    res = df.copy()

    # 1. Distance & Scheduled Duration
    res["distance_miles"] = res["DISTANCE"].astype(np.int16)
    res["scheduled_duration_minutes"] = res["SCHEDULED_TIME"].astype(np.float32)

    # 2. Scheduled Speed (mph) = distance / (duration_minutes / 60)
    durations_hr = res["scheduled_duration_minutes"].to_numpy() / 60.0
    distances = res["distance_miles"].to_numpy()

    # Guard against division by zero or negative durations
    valid_mask = durations_hr > (5.0 / 60.0)  # at least 5 minutes duration
    raw_speed = np.empty_like(durations_hr, dtype=np.float32)

    raw_speed[valid_mask] = (distances[valid_mask] / durations_hr[valid_mask]).astype(np.float32)
    raw_speed[~valid_mask] = default_speed_mph

    # Cap non-physical extreme speeds (e.g. data errors outside 50-700 mph)
    med_val = float(np.median(raw_speed[valid_mask])) if valid_mask.any() else default_speed_mph
    clean_speed = np.where((raw_speed >= 50.0) & (raw_speed <= 750.0), raw_speed, med_val)

    res["scheduled_speed_mph"] = clean_speed.astype(np.float32)

    logger.debug(f"Added route features (median speed: {med_val:.1f} mph).")
    return res
