"""
loader.py — Raw Data Loading Module for Project 131
Loads Kaggle 2015 Flight Delays CSV files with optimized memory-downcasted dtypes.
Preserves original CSV files without any modification.
"""

import pandas as pd
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Base path for raw data — relative to backend root
RAW_DATA_DIR = Path(__file__).parent.parent.parent / "data" / "raw"

# ─────────────────────────────────────────────────────────────
# Memory-downcasted dtype specification for flights.csv
# Downcasts 64-bit types to int8/int16/float32 and category
# Reduces memory footprint from 1.4 GB to < 450 MB in RAM
# ─────────────────────────────────────────────────────────────
FLIGHTS_DTYPES = {
    "YEAR": "int16",
    "MONTH": "int8",
    "DAY": "int8",
    "DAY_OF_WEEK": "int8",
    "AIRLINE": "category",
    "FLIGHT_NUMBER": "int32",
    "TAIL_NUMBER": "object",
    "ORIGIN_AIRPORT": "object",        # string object to handle both IATA and 5-digit DOT codes
    "DESTINATION_AIRPORT": "object",   # string object to handle both IATA and 5-digit DOT codes
    "SCHEDULED_DEPARTURE": "int16",    # HHMM (0 to 2359) fits in int16
    "DEPARTURE_TIME": "float32",
    "DEPARTURE_DELAY": "float32",
    "TAXI_OUT": "float32",
    "WHEELS_OFF": "float32",
    "SCHEDULED_TIME": "float32",
    "ELAPSED_TIME": "float32",
    "AIR_TIME": "float32",
    "DISTANCE": "int16",               # Max distance ~4983 miles fits in int16
    "WHEELS_ON": "float32",
    "TAXI_IN": "float32",
    "SCHEDULED_ARRIVAL": "int16",      # HHMM (0 to 2359) fits in int16
    "ARRIVAL_TIME": "float32",
    "ARRIVAL_DELAY": "float32",        # TARGET — can be negative (early arrival)
    "DIVERTED": "int8",
    "CANCELLED": "int8",
    "CANCELLATION_REASON": "category",
    "AIR_SYSTEM_DELAY": "float32",
    "SECURITY_DELAY": "float32",
    "AIRLINE_DELAY": "float32",
    "LATE_AIRCRAFT_DELAY": "float32",
    "WEATHER_DELAY": "float32",
}

AIRPORTS_DTYPES = {
    "IATA_CODE": "object",
    "AIRPORT": "object",
    "CITY": "object",
    "STATE": "category",
    "COUNTRY": "category",
    "LATITUDE": "float32",
    "LONGITUDE": "float32",
}

AIRLINES_DTYPES = {
    "IATA_CODE": "category",
    "AIRLINE": "object",
}


def load_flights(raw_dir: Path = RAW_DATA_DIR, chunksize: int = None) -> pd.DataFrame:
    """
    Load flights.csv with explicit memory-downcasted dtypes.

    Args:
        raw_dir: Path to directory containing raw CSV files.
        chunksize: Optional chunk size for iterator-based loading.

    Returns:
        DataFrame or TextFileReader (if chunksize is set).
    """
    flights_path = Path(raw_dir) / "flights.csv"

    if not flights_path.exists():
        raise FileNotFoundError(
            f"flights.csv not found at {flights_path}\n"
            f"Expected location: {raw_dir}"
        )

    logger.info(f"Loading flights.csv from {flights_path} (560+ MB) ...")

    df = pd.read_csv(
        flights_path,
        dtype=FLIGHTS_DTYPES,
        low_memory=False,
        chunksize=chunksize,
    )

    if chunksize is None:
        # Ensure airport identifiers are clean strings
        df["ORIGIN_AIRPORT"] = df["ORIGIN_AIRPORT"].astype(str)
        df["DESTINATION_AIRPORT"] = df["DESTINATION_AIRPORT"].astype(str)
        logger.info(f"  Successfully loaded {len(df):,} rows × {len(df.columns)} columns.")

    return df


def load_airports(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load airports.csv (322 airports with IATA codes, coordinates)."""
    path = Path(raw_dir) / "airports.csv"
    if not path.exists():
        raise FileNotFoundError(f"airports.csv not found at {path}")

    df = pd.read_csv(path, dtype=AIRPORTS_DTYPES)
    logger.info(f"Loaded airports.csv: {len(df)} airports.")
    return df


def load_airlines(raw_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Load airlines.csv (14 airlines with IATA codes and full names)."""
    path = Path(raw_dir) / "airlines.csv"
    if not path.exists():
        raise FileNotFoundError(f"airlines.csv not found at {path}")

    df = pd.read_csv(path, dtype=AIRLINES_DTYPES)
    logger.info(f"Loaded airlines.csv: {len(df)} airlines.")
    return df


def load_all(raw_dir: Path = RAW_DATA_DIR) -> dict:
    """Convenience function: load all three reference datasets as a dict."""
    return {
        "flights": load_flights(raw_dir),
        "airports": load_airports(raw_dir),
        "airlines": load_airlines(raw_dir),
    }
