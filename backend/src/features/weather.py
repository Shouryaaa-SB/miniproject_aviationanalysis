"""
weather.py — Weather Feature Integration (Phase 2 Placeholder)

In Phase 1, weather is SKIPPED — we build the baseline model first.

In Phase 2, this module will:
  1. Load NOAA ASOS data for the top airports
  2. Match weather records to flights by airport code + scheduled departure hour
  3. Add origin_visibility, origin_wind_speed, origin_precipitation, etc.

BASELINE APPROACH (Phase 1):
-----------------------------
Without real weather data, we rely on:
  - MONTH and season to capture seasonal weather patterns
  - Historical delay rates per airport (which implicitly encode weather risk —
    airports with frequent weather delays will have higher historical rates)

This is not as accurate as real weather data, but it's honest and functional.

LIMITATION DOCUMENTATION:
--------------------------
The model in Phase 1 cannot distinguish between:
  - A clear January day at Chicago O'Hare (low weather risk)
  - A blizzard in January at Chicago O'Hare (high weather risk)

It will instead predict based on January's HISTORICAL average risk at ORD.
This underestimates prediction accuracy for weather-driven extreme events.
"""

import pandas as pd
import logging

logger = logging.getLogger(__name__)

WEATHER_AVAILABLE = False   # Set to True when NOAA data is downloaded


def add_weather_features(df: pd.DataFrame, weather_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Add weather features to the flight DataFrame.

    If weather_df is None (Phase 1 baseline):
        - Adds placeholder NaN columns
        - Logs the limitation

    If weather_df is provided (Phase 2):
        - Matches on airport + hour
        - Joins visibility, wind speed, precipitation
    """
    result = df.copy()

    if weather_df is None or not WEATHER_AVAILABLE:
        logger.warning(
            "Weather data not available (Phase 1 baseline). "
            "Adding placeholder columns. Model will rely on seasonal proxies."
        )
        # Add placeholder columns so the pipeline schema is consistent
        result["origin_visibility"] = float("nan")
        result["origin_wind_speed"] = float("nan")
        result["origin_precipitation"] = float("nan")
        result["dest_visibility"] = float("nan")
        return result

    # ── Phase 2: Real weather join (to be implemented) ────────────
    # weather_df expected columns:
    #   IATA_CODE, year, month, day, hour,
    #   visibility_miles, wind_speed_knots, precipitation_inches

    # Join on origin airport + scheduled departure date/hour
    # (implementation to follow in Phase 2)
    raise NotImplementedError("Phase 2 weather integration not yet implemented.")
