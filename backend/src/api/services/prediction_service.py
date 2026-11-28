"""
prediction_service.py — Prediction Service & Feature Synthesis for Project 131

Translates API PredictRequest payloads into the 32-feature matrix, executes
calibrated LightGBM classification and L1 regression, and computes native
TreeSHAP feature contributions.
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, List

from src.features.pipeline import FEATURE_COLUMNS
from src.features.temporal import SEASON_MAP, HOLIDAY_MMDD, NEAR_HOLIDAY_MMDD
from src.features.historical import PRIOR_DELAY_RATE, PRIOR_MEAN_DELAY
from src.models.classifier import (
    predict_lgbm_calibrated,
    _prepare_lgb_X,
)
from src.models.regressor import predict_lgbm_reg
from src.api.schemas import (
    PredictRequest,
    PredictResponse,
    FeatureContribution,
    RiskLevel,
)
from src.api.dependencies import ModelManager

logger = logging.getLogger(__name__)

# Complete mapping for all 32 features in FEATURE_COLUMNS
FEATURE_DISPLAY_NAMES: Dict[str, str] = {
    "departure_hour": "Departure Hour",
    "day_of_week": "Day of Week",
    "is_weekend": "Weekend Schedule",
    "month": "Month of Operation",
    "season": "Operational Season",
    "hour_sin": "Time of Day (Cyclic Sin)",
    "hour_cos": "Time of Day (Cyclic Cos)",
    "month_sin": "Seasonality (Cyclic Sin)",
    "month_cos": "Seasonality (Cyclic Cos)",
    "is_holiday": "US Federal Holiday",
    "is_near_holiday": "Holiday Travel Window",
    "distance_miles": "Flight Distance",
    "scheduled_duration_minutes": "Scheduled Flight Duration",
    "scheduled_speed_mph": "Scheduled Cruise Speed",
    "origin_hourly_sched_dep": "Origin Hourly Departures",
    "dest_hourly_sched_arr": "Destination Arrival Volume",
    "origin_congestion_ratio": "Origin Congestion Ratio",
    "airline_hist_flight_count": "Carrier Historical Volume",
    "airline_hist_delay_rate": "Airline Historical Delay Rate",
    "airline_hist_mean_delay": "Airline Historical Mean Delay",
    "origin_hist_flight_count": "Origin Historical Volume",
    "origin_hist_delay_rate": "Origin Airport Historical Delay",
    "origin_hist_mean_delay": "Origin Airport Mean Delay",
    "dest_hist_flight_count": "Destination Historical Volume",
    "dest_hist_delay_rate": "Destination Historical Delay",
    "dest_hist_mean_delay": "Destination Mean Delay",
    "route_hist_flight_count": "Route Historical Volume",
    "route_hist_delay_rate": "Route Historical Delay Rate",
    "route_hist_mean_delay": "Route Historical Mean Delay",
    "AIRLINE": "Operating Carrier",
    "ORIGIN_AIRPORT": "Origin Airport",
    "DESTINATION_AIRPORT": "Destination Airport",
}


class PredictionService:
    """
    Handles end-to-end feature preparation and model inference.
    """

    def __init__(self, model_manager: ModelManager):
        self.mm = model_manager

    def _resolve_airport_code(self, code: str) -> str:
        """Translate 5-digit DOT airport IDs to 3-letter IATA codes when known."""
        cleaned = code.strip().upper()
        return self.mm.dot_to_iata.get(cleaned, cleaned)

    def _lookup_dest_hourly_arr(self, dest_iata: str, arr_hour: int) -> float:
        """Retrieve real average hourly scheduled arrivals for destination and hour."""
        self.mm.ensure_aggregates()
        if self.mm.airport_arr_hourly is not None:
            sub = self.mm.airport_arr_hourly[
                (self.mm.airport_arr_hourly["airport"] == dest_iata)
                & (self.mm.airport_arr_hourly["arr_h"] == arr_hour)
            ]
            if not sub.empty:
                return max(float(sub["arr_cnt"].iloc[0]) / 365.0, 1.0)
        return self.mm.global_dep_baseline

    def build_feature_dataframe(self, req: PredictRequest) -> pd.DataFrame:
        """
        Synthesizes a 1-row DataFrame containing all 32 required features
        matching FEATURE_COLUMNS and their expected data types.
        """
        airline = req.airline.strip().upper()
        origin = self._resolve_airport_code(req.origin)
        dest = self._resolve_airport_code(req.destination)

        if origin == dest:
            raise ValueError(f"Origin and destination resolve to the same airport ('{origin}').")

        hour = req.departure_hour
        dow = req.day_of_week
        month = req.month

        # Resolve calendar day for official US holiday lookup if provided
        cal_day = req.day
        if req.date:
            dt_parts = req.date.strip()[:10].split("-")
            month = int(dt_parts[1])
            cal_day = int(dt_parts[2])

        if cal_day is not None:
            mmdd = month * 100 + cal_day
            is_holiday = 1 if mmdd in HOLIDAY_MMDD else 0
            is_near_holiday = 1 if mmdd in NEAR_HOLIDAY_MMDD else 0
        else:
            is_holiday = 0
            is_near_holiday = 0

        # 1. Temporal Features (11)
        is_weekend = 1 if dow in [6, 7] else 0
        season = SEASON_MAP.get(month, "Summer")
        hour_sin = np.sin(2.0 * np.pi * hour / 24.0)
        hour_cos = np.cos(2.0 * np.pi * hour / 24.0)
        month_sin = np.sin(2.0 * np.pi * (month - 1) / 12.0)
        month_cos = np.cos(2.0 * np.pi * (month - 1) / 12.0)

        # 2. Route Geometry & Kinetics (3)
        dist = req.distance_miles
        dur = req.scheduled_duration_minutes

        # Check route geometry lookup if values were not passed
        if (dist is None or dur is None) and self.mm.route_geometry is not None:
            if (origin, dest) in self.mm.route_geometry.index:
                geo = self.mm.route_geometry.loc[(origin, dest)]
                if dist is None:
                    dist = float(geo["median_distance"])
                if dur is None:
                    dur = float(geo["median_duration"])

        # Fallbacks for unknown routes
        if dist is None:
            dist = 800.0
        if dur is None:
            dur = 120.0

        dur_hr = max(dur / 60.0, 5.0 / 60.0)
        raw_speed = dist / dur_hr
        speed = float(np.clip(raw_speed, 50.0, 750.0))

        # 3. Scheduled Congestion Features (3)
        if self.mm.congestion_baseline is not None and origin in self.mm.congestion_baseline.index:
            origin_base = float(self.mm.congestion_baseline.loc[origin, "origin_baseline_hourly_dep"])
        else:
            origin_base = self.mm.global_dep_baseline

        if req.airport_traffic is not None:
            hourly_dep = float(req.airport_traffic)
        else:
            # Diurnal schedule pattern: peaks at 07:00-09:00 and 16:00-19:00
            mult = 1.35 if (7 <= hour <= 9 or 16 <= hour <= 19) else (0.5 if (hour < 6 or hour > 22) else 1.0)
            hourly_dep = origin_base * mult

        est_arr_hour = int((hour + round(dur / 60.0)) % 24)
        hourly_arr = self._lookup_dest_hourly_arr(dest, est_arr_hour)
        cong_ratio = hourly_dep / max(origin_base, 0.1)

        # 4. Historical Delay Statistics (12)
        if self.mm.airline_stats is not None and airline in self.mm.airline_stats.index:
            a_row = self.mm.airline_stats.loc[airline]
            a_cnt = int(a_row["airline_hist_flight_count"])
            a_rate = float(a_row["airline_hist_delay_rate"])
            a_mean = float(a_row["airline_hist_mean_delay"])
        else:
            a_cnt, a_rate, a_mean = 0, PRIOR_DELAY_RATE, PRIOR_MEAN_DELAY

        if self.mm.origin_stats is not None and origin in self.mm.origin_stats.index:
            o_row = self.mm.origin_stats.loc[origin]
            o_cnt = int(o_row["origin_hist_flight_count"])
            o_rate = float(o_row["origin_hist_delay_rate"])
            o_mean = float(o_row["origin_hist_mean_delay"])
        else:
            o_cnt, o_rate, o_mean = 0, PRIOR_DELAY_RATE, PRIOR_MEAN_DELAY

        if self.mm.dest_stats is not None and dest in self.mm.dest_stats.index:
            d_row = self.mm.dest_stats.loc[dest]
            d_cnt = int(d_row["dest_hist_flight_count"])
            d_rate = float(d_row["dest_hist_delay_rate"])
            d_mean = float(d_row["dest_hist_mean_delay"])
        else:
            d_cnt, d_rate, d_mean = 0, PRIOR_DELAY_RATE, PRIOR_MEAN_DELAY

        route_key = f"{origin}_{dest}"
        if self.mm.route_stats is not None and route_key in self.mm.route_stats.index:
            r_row = self.mm.route_stats.loc[route_key]
            r_cnt = int(r_row["route_hist_flight_count"])
            r_rate = float(r_row["route_hist_delay_rate"])
            r_mean = float(r_row["route_hist_mean_delay"])
        else:
            r_cnt, r_rate, r_mean = 0, PRIOR_DELAY_RATE, PRIOR_MEAN_DELAY

        feat_dict = {
            "departure_hour": np.int8(hour),
            "day_of_week": np.int8(dow),
            "is_weekend": np.int8(is_weekend),
            "month": np.int8(month),
            "season": season,
            "hour_sin": np.float32(hour_sin),
            "hour_cos": np.float32(hour_cos),
            "month_sin": np.float32(month_sin),
            "month_cos": np.float32(month_cos),
            "is_holiday": np.int8(is_holiday),
            "is_near_holiday": np.int8(is_near_holiday),
            "distance_miles": np.int16(round(dist)),
            "scheduled_duration_minutes": np.float32(dur),
            "scheduled_speed_mph": np.float32(speed),
            "origin_hourly_sched_dep": np.int16(round(hourly_dep)),
            "dest_hourly_sched_arr": np.int16(round(hourly_arr)),
            "origin_congestion_ratio": np.float32(cong_ratio),
            "airline_hist_flight_count": np.int32(a_cnt),
            "airline_hist_delay_rate": np.float32(a_rate),
            "airline_hist_mean_delay": np.float32(a_mean),
            "origin_hist_flight_count": np.int32(o_cnt),
            "origin_hist_delay_rate": np.float32(o_rate),
            "origin_hist_mean_delay": np.float32(o_mean),
            "dest_hist_flight_count": np.int32(d_cnt),
            "dest_hist_delay_rate": np.float32(d_rate),
            "dest_hist_mean_delay": np.float32(d_mean),
            "route_hist_flight_count": np.int32(r_cnt),
            "route_hist_delay_rate": np.float32(r_rate),
            "route_hist_mean_delay": np.float32(r_mean),
            "AIRLINE": airline,
            "ORIGIN_AIRPORT": origin,
            "DESTINATION_AIRPORT": dest,
        }

        df = pd.DataFrame([feat_dict])[FEATURE_COLUMNS]
        for cat_col in ["AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "season"]:
            df[cat_col] = df[cat_col].astype("category")

        return df

    def predict(self, req: PredictRequest) -> PredictResponse:
        """
        Executes classification, regression, and TreeSHAP explainability.
        """
        if not self.mm.is_loaded:
            raise RuntimeError("ModelManager has not loaded models yet.")

        airline = req.airline.strip().upper()
        origin = self._resolve_airport_code(req.origin)
        dest = self._resolve_airport_code(req.destination)

        df_feat = self.build_feature_dataframe(req)

        # 1. Calibrated Classification
        clf_res = predict_lgbm_calibrated(
            self.mm.classifier,
            self.mm.clf_cat_encoders,
            df_feat,
            raw_threshold=self.mm.raw_threshold,
            scale_pos_weight=self.mm.scale_pos_weight,
        )
        p_cal = float(clf_res["delay_probability"][0])
        p_cal = round(float(np.clip(p_cal, 0.0, 1.0)), 4)

        # 2. L1 Regression (Preserving negative values for early arrivals)
        pred_delay_arr = predict_lgbm_reg(
            self.mm.regressor,
            self.mm.reg_cat_encoders,
            df_feat,
        )
        pred_delay_minutes = round(float(pred_delay_arr[0]), 1)

        # 3. Risk Level Determination
        if p_cal >= 0.30:
            risk_level: RiskLevel = "HIGH"
        elif p_cal >= 0.15:
            risk_level: RiskLevel = "MODERATE"
        else:
            risk_level: RiskLevel = "LOW"

        # 4. Confidence Metric (Distance from decision boundary tau_cal = 0.2036)
        tau_cal = self.mm.calibrated_threshold
        dist_boundary = abs(p_cal - tau_cal)
        confidence = round(float(0.70 + 0.28 * min(dist_boundary / 0.30, 1.0)), 2)

        # 5. TreeSHAP Feature Contributions
        X_arr, _ = _prepare_lgb_X(df_feat, cat_encoders=self.mm.clf_cat_encoders, fit=False)
        shap_values = self.mm.classifier.booster_.predict(X_arr, pred_contrib=True)[0]
        feature_shaps = shap_values[:-1]  # Exclude base value

        # Select top 6 features by absolute contribution
        top_indices = np.argsort(np.abs(feature_shaps))[::-1][:6]
        contributions: List[FeatureContribution] = []

        major_risk_factors: List[str] = []
        seen_factors = set()

        def _add_factor(text: str):
            if text not in seen_factors:
                seen_factors.add(text)
                major_risk_factors.append(text)

        is_rush_hour = (7 <= req.departure_hour <= 9) or (16 <= req.departure_hour <= 20)

        for idx in top_indices:
            feat_key = FEATURE_COLUMNS[idx]
            val = float(feature_shaps[idx])
            direction = "increase" if val > 0 else "decrease"
            display_name = FEATURE_DISPLAY_NAMES.get(feat_key, feat_key)

            contributions.append(
                FeatureContribution(
                    feature=display_name,
                    contribution=round(abs(val), 3),
                    direction=direction,
                )
            )

            # Highlight significant risk contributors without duplicates
            if val > 0.15:
                if feat_key in ["departure_hour", "hour_sin", "hour_cos"]:
                    if is_rush_hour:
                        _add_factor(f"Peak departure hour ({req.departure_hour:02d}:00)")
                    else:
                        _add_factor(f"Departure time window ({req.departure_hour:02d}:00)")
                elif feat_key in ["origin_congestion_ratio", "origin_hourly_sched_dep"]:
                    _add_factor(f"High origin departure traffic at {origin}")
                elif feat_key in ["airline_hist_delay_rate", "airline_hist_mean_delay", "AIRLINE"]:
                    _add_factor(f"Carrier delay risk profile ({airline})")
                elif feat_key in ["dest_hist_delay_rate", "dest_hist_mean_delay", "DESTINATION_AIRPORT", "dest_hourly_sched_arr"]:
                    _add_factor(f"Destination corridor congestion at {dest}")
                elif feat_key in ["route_hist_delay_rate", "route_hist_mean_delay"]:
                    _add_factor(f"Route historical delay tendency ({origin}→{dest})")
                elif feat_key in ["origin_hist_delay_rate", "origin_hist_mean_delay", "ORIGIN_AIRPORT"]:
                    _add_factor(f"Origin hub operational risk ({origin})")
                elif feat_key in ["scheduled_duration_minutes", "distance_miles"]:
                    _add_factor("Extended flight duration exposure")

        if not major_risk_factors:
            if risk_level == "LOW":
                major_risk_factors.append("Nominal schedule and traffic conditions")
            else:
                major_risk_factors.append("Moderate corridor congestion and seasonal variance")

        # 6. Suggested Actions
        suggested_actions: List[str] = []
        if risk_level == "HIGH":
            suggested_actions.extend([
                "Alert gate and ramp operations for an extended turnaround buffer.",
                "Review alternate ATC routings to bypass regional congestion corridors.",
                "Proactively notify dispatch to monitor inbound aircraft turn status.",
            ])
            if req.departure_hour >= 16:
                suggested_actions.append("Consider re-accommodating high-priority passengers to early morning flights.")
        elif risk_level == "MODERATE":
            suggested_actions.extend([
                "Monitor origin airport taxiway congestion and pushback clearances.",
                "Verify aircraft turnaround schedule for prior-leg delay propagation.",
                "Standard delay buffer recommended in ground operations.",
            ])
        else:
            suggested_actions.extend([
                "Favorable flight delay risk profile; standard operational turnaround.",
                "Maintain scheduled boarding and pushback procedures.",
            ])

        return PredictResponse(
            delay_probability=p_cal,
            predicted_delay_minutes=pred_delay_minutes,
            risk_level=risk_level,
            confidence=confidence,
            major_risk_factors=major_risk_factors[:4],
            feature_contributions=contributions,
            suggested_actions=suggested_actions,
        )
