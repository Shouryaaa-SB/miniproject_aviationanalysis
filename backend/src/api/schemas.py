"""
schemas.py — Pydantic API Schemas

These models are the Python equivalent of the TypeScript types in
the React frontend's src/types/index.ts.

IMPORTANT: The field names and types here must match the TypeScript
types EXACTLY. Any mismatch will cause the frontend to silently fail
(it will receive data it doesn't understand and show nothing).
"""

import calendar
from datetime import datetime
from typing import Optional, Literal
from pydantic import BaseModel, Field, field_validator, model_validator

# ─────────────────────────────────────────────────────────────
# Shared Types
# ─────────────────────────────────────────────────────────────

RiskLevel = Literal["LOW", "MODERATE", "HIGH"]


# ─────────────────────────────────────────────────────────────
# Health & Reference Metadata
# ─────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str
    timestamp: str


class ReferenceItem(BaseModel):
    code: str
    name: str


class MetadataResponse(BaseModel):
    airlines: list[ReferenceItem]
    airports: list[ReferenceItem]


# ─────────────────────────────────────────────────────────────
# Prediction (core ML interface)
# ─────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    """
    All fields the frontend sends for a single-flight prediction.
    Every field is pre-departure information — no leakage possible.
    """
    airline: str = Field(..., min_length=2, max_length=10, description="2-letter IATA airline code, e.g. 'WN'")
    origin: str = Field(..., min_length=2, max_length=10, description="IATA origin airport code or DOT ID, e.g. 'ORD'")
    destination: str = Field(..., min_length=2, max_length=10, description="IATA destination airport code or DOT ID, e.g. 'LAX'")
    departure_hour: int = Field(..., ge=0, le=23, description="Scheduled departure hour (0–23)")
    day_of_week: int = Field(..., ge=1, le=7, description="1=Monday … 7=Sunday")
    month: int = Field(..., ge=1, le=12, description="Month of flight (1–12)")
    day: Optional[int] = Field(None, ge=1, le=31, description="Calendar day of month (1–31) for holiday calculation")
    date: Optional[str] = Field(None, description="ISO flight date (YYYY-MM-DD) for holiday calculation")
    scheduled_duration_minutes: Optional[float] = Field(None, gt=0, le=1440, description="Published flight duration in minutes")
    distance_miles: Optional[float] = Field(None, gt=0, le=15000, description="Route distance in miles")
    # Weather placeholders (Phase 2 — inactive when live NOAA feed is unconfigured)
    visibility: Optional[float] = Field(None, ge=0, description="Visibility in miles (placeholder)")
    wind_speed: Optional[float] = Field(None, ge=0, description="Wind speed in knots (placeholder)")
    precipitation: Optional[float] = Field(None, ge=0, description="Precipitation in inches/hr (placeholder)")
    # Traffic
    airport_traffic: Optional[int] = Field(None, ge=1, le=1000, description="Scheduled departures in same hour at origin")

    @field_validator("airline", "origin", "destination")
    @classmethod
    def normalize_non_empty_code(cls, v: str) -> str:
        cleaned = v.strip().upper()
        if len(cleaned) < 2:
            raise ValueError("Code must contain at least 2 non-whitespace characters.")
        return cleaned

    @model_validator(mode="after")
    def validate_route_and_calendar(self):
        if self.origin == self.destination:
            raise ValueError("Origin and destination airports cannot be the same.")

        # Validate date string format if supplied
        if self.date is not None:
            raw_date = self.date.strip()
            if not raw_date:
                raise ValueError("Date string cannot be empty if provided.")
            try:
                parsed = datetime.strptime(raw_date[:10], "%Y-%m-%d")
            except ValueError as exc:
                raise ValueError("Invalid date format; expected YYYY-MM-DD.") from exc
            # Also verify day fits parsed month
            max_days = calendar.monthrange(parsed.year, parsed.month)[1]
            if parsed.day > max_days:
                raise ValueError(f"Day {parsed.day} is invalid for month {parsed.month}.")

        # Validate (month, day) calendar consistency (using non-leap 2015 baseline)
        if self.day is not None:
            max_days = calendar.monthrange(2015, self.month)[1]
            if self.day > max_days:
                raise ValueError(f"Day {self.day} is invalid for month {self.month} (max {max_days}).")

        return self


class FeatureContribution(BaseModel):
    feature: str
    contribution: float
    direction: Literal["increase", "decrease"]


class PredictResponse(BaseModel):
    delay_probability: float = Field(..., description="Probability of arriving >15 min late (0.0–1.0)")
    predicted_delay_minutes: float = Field(..., description="Estimated arrival delay in minutes")
    risk_level: RiskLevel
    confidence: Optional[float] = None
    major_risk_factors: list[str]
    feature_contributions: list[FeatureContribution]
    suggested_actions: list[str]


# ─────────────────────────────────────────────────────────────
# Dashboard
# ─────────────────────────────────────────────────────────────

class KPIs(BaseModel):
    total_flights_analyzed: int
    predicted_delayed_flights: int
    average_predicted_delay_minutes: float
    high_risk_flights: int
    model_roc_auc: float


class DelayTrendPoint(BaseModel):
    date: str
    delayed: int
    on_time: int


class AirlineComparison(BaseModel):
    airline_code: str
    airline_name: str
    delay_rate: float


class HourlyTrafficPoint(BaseModel):
    hour: int
    flight_count: int


class HighRiskFlight(BaseModel):
    flight_number: str
    origin: str
    destination: str
    departure_time: str
    delay_probability: float
    risk_level: RiskLevel
    predicted_delay_minutes: float


class WeatherAlert(BaseModel):
    airport: str
    condition: str
    severity: RiskLevel


class CongestionAlert(BaseModel):
    airport: str
    traffic_volume: int
    congestion_level: RiskLevel


class DashboardOverview(BaseModel):
    kpis: KPIs
    delay_trend: list[DelayTrendPoint]
    airline_comparison: list[AirlineComparison]
    hourly_traffic: list[HourlyTrafficPoint]
    high_risk_flights: list[HighRiskFlight]
    weather_alerts: list[WeatherAlert]
    congestion_alerts: list[CongestionAlert]


# ─────────────────────────────────────────────────────────────
# Flights
# ─────────────────────────────────────────────────────────────

class Flight(BaseModel):
    flight_number: str
    airline_code: str
    airline_name: str
    origin: str
    destination: str
    origin_name: Optional[str] = None
    destination_name: Optional[str] = None
    departure_time: str
    scheduled_duration_minutes: float
    distance_miles: float
    delay_probability: float
    predicted_delay_minutes: float
    risk_level: RiskLevel
    major_risk_factors: list[str]
    actual_delay_minutes: Optional[float] = None
    prediction_source: Optional[str] = "lgbm_model"


class FlightsResponse(BaseModel):
    total: int
    page: int
    page_size: int
    flights: list[Flight]


# ─────────────────────────────────────────────────────────────
# Weather
# ─────────────────────────────────────────────────────────────

class WeatherRecord(BaseModel):
    airport: str
    timestamp: str
    visibility_miles: float
    wind_speed_knots: float
    precipitation_inches: float
    condition: str
    delay_risk_contribution: float


class AirportWeatherSummary(BaseModel):
    airport: str
    avg_visibility: float
    avg_wind_speed: float
    total_precipitation: float
    weather_delay_rate: float


class WeatherResponse(BaseModel):
    weather_records: list[WeatherRecord]
    airport_summary: list[AirportWeatherSummary]


# ─────────────────────────────────────────────────────────────
# Congestion
# ─────────────────────────────────────────────────────────────

class CongestionRecord(BaseModel):
    airport: str
    hour: int
    date: str
    departure_count: int
    arrival_count: int
    total_traffic: int
    congestion_level: RiskLevel
    delay_rate: float


class AirportCongestionSummary(BaseModel):
    airport: str
    airport_name: str
    avg_daily_traffic: float
    peak_hour: int
    avg_delay_rate: float
    congestion_alerts: int


class CongestionResponse(BaseModel):
    congestion_records: list[CongestionRecord]
    airport_summary: list[AirportCongestionSummary]


# ─────────────────────────────────────────────────────────────
# Reports
# ─────────────────────────────────────────────────────────────

class ReportFlight(BaseModel):
    flight_number: str
    airline_code: str
    airline_name: str
    origin: str
    destination: str
    origin_name: Optional[str] = None
    destination_name: Optional[str] = None
    departure_time: str
    delay_probability: float
    predicted_delay_minutes: float
    risk_level: RiskLevel
    major_risk_factors: list[str]
    actual_delay_minutes: Optional[float] = None
    prediction_source: Optional[str] = "lgbm_model"


class AirportRiskSummary(BaseModel):
    airport: str
    high_risk_count: int
    moderate_risk_count: int
    low_risk_count: int


class ReportsResponse(BaseModel):
    total: int
    page: int
    page_size: int
    report_generated_at: str
    reports: list[ReportFlight]
    airport_risk_summary: list[AirportRiskSummary]
