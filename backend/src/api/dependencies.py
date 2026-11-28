"""
dependencies.py — Shared Dependencies & Model Management for Project 131 API

Loads ML models, encoders, metadata, and lookup tables ONCE during application
startup (lifespan), maintaining clean separation from route definitions.
Also computes and caches lightweight 2015 historical summary tables from
completed_flights.parquet once per process without modifying any data artifacts.
"""

import json
import logging
from pathlib import Path
from typing import Optional, Dict, Any
import pandas as pd
import lightgbm as lgb

from src.models.classifier import load_classifier, compute_calibrated_threshold
from src.models.regressor import load_regressor

logger = logging.getLogger(__name__)

BACKEND_DIR = Path(__file__).parent.parent.parent.resolve()
SAVED_MODELS_DIR = BACKEND_DIR / "saved_models"
DATA_PROCESSED_DIR = BACKEND_DIR / "data" / "processed"
LOOKUPS_DIR = DATA_PROCESSED_DIR / "lookups"
RAW_DATA_DIR = BACKEND_DIR / "data" / "raw"


class ModelManager:
    """
    Singleton container holding all loaded ML models and lookups in memory.
    Ensures zero I/O overhead on live predict requests.
    """

    def __init__(self, models_dir: Path = SAVED_MODELS_DIR):
        self.models_dir = Path(models_dir)
        self.is_loaded = False

        # ML Models
        self.classifier: Optional[lgb.LGBMClassifier] = None
        self.clf_cat_encoders: Optional[dict] = None
        self.raw_threshold: float = 0.510
        self.calibrated_threshold: float = 0.203557
        self.scale_pos_weight: float = 4.0723303940756255

        self.regressor: Optional[lgb.LGBMRegressor] = None
        self.reg_cat_encoders: Optional[dict] = None

        self.metadata: Dict[str, Any] = {}

        # Lookups
        self.airlines_df: Optional[pd.DataFrame] = None
        self.airline_names: Dict[str, str] = {}
        self.airports_df: Optional[pd.DataFrame] = None
        self.airport_names: Dict[str, str] = {}

        self.congestion_baseline: Optional[pd.DataFrame] = None
        self.global_dep_baseline: float = 6.1004

        self.route_geometry: Optional[pd.DataFrame] = None
        self.airline_stats: Optional[pd.DataFrame] = None
        self.origin_stats: Optional[pd.DataFrame] = None
        self.dest_stats: Optional[pd.DataFrame] = None
        self.route_stats: Optional[pd.DataFrame] = None
        self.dot_to_iata: Dict[str, str] = {}
        self.iata_to_dot: Dict[str, str] = {}

        # Real 2015 aggregated analytics tables (built lazily once from completed_flights.parquet)
        self._aggregates_loaded: bool = False
        self.monthly_airline_agg: Optional[pd.DataFrame] = None
        self.hourly_airline_agg: Optional[pd.DataFrame] = None
        self.airport_dep_hourly: Optional[pd.DataFrame] = None
        self.airport_arr_hourly: Optional[pd.DataFrame] = None

    def load_all(self):
        """Load all model checkpoints and lookup tables into memory."""
        logger.info("Initializing ModelManager: loading ML models and lookup tables...")

        # 1. Load Classifier
        clf, clf_enc, raw_thr = load_classifier(self.models_dir)
        self.classifier = clf
        self.clf_cat_encoders = clf_enc
        self.raw_threshold = raw_thr

        # 2. Load Regressor
        reg, reg_enc = load_regressor(self.models_dir)
        self.regressor = reg
        self.reg_cat_encoders = reg_enc

        # 3. Load Metadata
        meta_path = self.models_dir / "model_metadata.json"
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
            clf_meta = self.metadata.get("classification", {})
            self.scale_pos_weight = clf_meta.get("scale_pos_weight", 4.0723303940756255)
            self.calibrated_threshold = clf_meta.get("calibrated_threshold", 0.203557)
        else:
            self.calibrated_threshold = compute_calibrated_threshold(self.raw_threshold, self.scale_pos_weight)

        # 4. Load Reference Data (Airlines & Airports)
        airlines_csv = RAW_DATA_DIR / "airlines.csv"
        if airlines_csv.exists():
            self.airlines_df = pd.read_csv(airlines_csv)
            self.airline_names = dict(zip(self.airlines_df["IATA_CODE"], self.airlines_df["AIRLINE"]))

        airports_csv = RAW_DATA_DIR / "airports.csv"
        if airports_csv.exists():
            self.airports_df = pd.read_csv(airports_csv)
            self.airport_names = dict(zip(self.airports_df["IATA_CODE"], self.airports_df["AIRPORT"]))

        # 5. Load Congestion Baselines
        cong_path = LOOKUPS_DIR / "origin_congestion_baseline.parquet"
        if cong_path.exists():
            self.congestion_baseline = pd.read_parquet(cong_path).set_index("ORIGIN_AIRPORT")

        pipe_meta_path = LOOKUPS_DIR / "pipeline_metadata.json"
        if pipe_meta_path.exists():
            with open(pipe_meta_path, "r", encoding="utf-8") as f:
                p_meta = json.load(f)
                self.global_dep_baseline = p_meta.get("global_dep_baseline", 6.1004)

        # 6. Load Route Geometry & Historical Lookups
        geo_path = LOOKUPS_DIR / "route_geometry.parquet"
        if geo_path.exists():
            self.route_geometry = pd.read_parquet(geo_path).set_index(["ORIGIN_AIRPORT", "DESTINATION_AIRPORT"])

        a_path = LOOKUPS_DIR / "airline_latest_train.parquet"
        if a_path.exists():
            self.airline_stats = pd.read_parquet(a_path).set_index("AIRLINE")

        o_path = LOOKUPS_DIR / "origin_latest_train.parquet"
        if o_path.exists():
            self.origin_stats = pd.read_parquet(o_path).set_index("ORIGIN_AIRPORT")

        d_path = LOOKUPS_DIR / "dest_latest_train.parquet"
        if d_path.exists():
            self.dest_stats = pd.read_parquet(d_path).set_index("DESTINATION_AIRPORT")

        r_path = LOOKUPS_DIR / "route_latest_train.parquet"
        if r_path.exists():
            self.route_stats = pd.read_parquet(r_path).set_index("route")

        # 7. Load DOT ID -> IATA Mapping
        dot_map_path = LOOKUPS_DIR / "dot_to_iata.json"
        if dot_map_path.exists():
            with open(dot_map_path, "r", encoding="utf-8") as f:
                self.dot_to_iata = json.load(f)
                self.iata_to_dot = {v: k for k, v in self.dot_to_iata.items()}

        self.is_loaded = True
        logger.info(
            f"ModelManager successfully loaded: "
            f"Classifier (trees={self.classifier.n_estimators_}), "
            f"Regressor (trees={self.regressor.n_estimators_}), "
            f"Thresholds (raw={self.raw_threshold:.3f}, cal={self.calibrated_threshold:.4f})"
        )

    def ensure_aggregates(self):
        """
        Lazily aggregates real 2015 monthly, carrier, and airport hourly statistics
        from completed_flights.parquet once per process (~1.2s).
        Normalizes Q4 5-digit DOT airport IDs to 3-letter IATA codes AFTER groupby.
        """
        if self._aggregates_loaded:
            return

        comp_path = DATA_PROCESSED_DIR / "completed_flights.parquet"
        if not comp_path.exists():
            logger.warning("completed_flights.parquet not found; historical aggregates unavailable.")
            self._aggregates_loaded = True
            return

        try:
            cf = pd.read_parquet(
                comp_path,
                columns=[
                    "MONTH",
                    "AIRLINE",
                    "ORIGIN_AIRPORT",
                    "DESTINATION_AIRPORT",
                    "SCHEDULED_DEPARTURE",
                    "SCHEDULED_ARRIVAL",
                    "delay_binary",
                    "delay_minutes",
                ],
            )
            cf["dep_h"] = (cf["SCHEDULED_DEPARTURE"] // 100).clip(0, 23).astype("int8")
            cf["arr_h"] = (cf["SCHEDULED_ARRIVAL"] // 100).clip(0, 23).astype("int8")
            cf["severe_delayed"] = (cf["delay_minutes"] > 60).astype("int8")

            # Monthly x Airline rollup
            self.monthly_airline_agg = (
                cf.groupby(["MONTH", "AIRLINE"], observed=True)
                .agg(
                    total=("delay_binary", "count"),
                    delayed=("delay_binary", "sum"),
                    delay_sum=("delay_minutes", "sum"),
                    severe_delayed=("severe_delayed", "sum"),
                )
                .reset_index()
            )
            self.monthly_airline_agg["AIRLINE"] = self.monthly_airline_agg["AIRLINE"].astype(str)

            # Monthly x Airline x Hour rollup
            self.hourly_airline_agg = (
                cf.groupby(["MONTH", "AIRLINE", "dep_h"], observed=True)
                .size()
                .reset_index(name="flight_count")
            )
            self.hourly_airline_agg["AIRLINE"] = self.hourly_airline_agg["AIRLINE"].astype(str)

            # Airport hourly departures & empirical delay rate (groupby first, then DOT->IATA map)
            dep_g = (
                cf.groupby(["ORIGIN_AIRPORT", "dep_h"], observed=True)
                .agg(dep_cnt=("delay_binary", "count"), del_sum=("delay_binary", "sum"))
                .reset_index()
            )
            dep_g["airport"] = dep_g["ORIGIN_AIRPORT"].astype(str).map(lambda x: self.dot_to_iata.get(x, x))
            self.airport_dep_hourly = (
                dep_g.groupby(["airport", "dep_h"], observed=True)[["dep_cnt", "del_sum"]]
                .sum()
                .reset_index()
            )

            # Airport hourly arrivals
            arr_g = (
                cf.groupby(["DESTINATION_AIRPORT", "arr_h"], observed=True)
                .size()
                .reset_index(name="arr_cnt")
            )
            arr_g["airport"] = arr_g["DESTINATION_AIRPORT"].astype(str).map(lambda x: self.dot_to_iata.get(x, x))
            self.airport_arr_hourly = (
                arr_g.groupby(["airport", "arr_h"], observed=True)["arr_cnt"]
                .sum()
                .reset_index()
            )

            self._aggregates_loaded = True
            logger.info("ModelManager: real 2015 aggregates built successfully from completed_flights.parquet.")
        except Exception as exc:
            logger.error(f"Failed to aggregate completed_flights.parquet: {exc}")
            self._aggregates_loaded = True


# Global singleton instance
_model_manager_instance: Optional[ModelManager] = None


def get_model_manager() -> ModelManager:
    """Dependency provider returning the loaded ModelManager instance."""
    global _model_manager_instance
    if _model_manager_instance is None:
        _model_manager_instance = ModelManager()
        _model_manager_instance.load_all()
    return _model_manager_instance
