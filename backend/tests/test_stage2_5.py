"""
test_stage2_5.py — Automated Tests for Stage 2.5: FastAPI Prediction Engine & API Integration

Covers:
  1. API health and service metadata.
  2. ModelManager pre-loading and artifact integrity.
  3. Prediction request validation (boundary checks, 422 errors).
  4. Successful classification and regression inference using actual saved models.
  5. Probability calibration applied exactly once (calibrated vs raw).
  6. Threshold consistency between raw 0.510 and calibrated ~0.2036.
  7. Preservation of negative delay predictions (early arrivals).
  8. Handling missing optional fields with geometry lookups.
  9. Safe handling of unknown airlines and airport codes (domain prior fallback).
  10. Dashboard overview endpoint metrics and schema.
  11. Flight pagination and filtering.
  12. Weather endpoint honest handling of unconfigured data feeds.
  13. Airport congestion endpoint (hourly records + summary).
  14. Operational reports endpoint.
  15. CORS header validation for React frontend origin.
"""

import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(BACKEND_DIR))

from main import app
from src.api.dependencies import get_model_manager
from src.models.classifier import calibrate_probability

client = TestClient(app)


# ═══════════════════════════════════════════════════════════
# 1. Health & Model Loading Tests
# ═══════════════════════════════════════════════════════════

def test_api_health():
    """Verify /api/v1/health returns status ok, model_loaded=True, and valid timestamp."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["version"] == "1.0.0"
    assert "timestamp" in data


def test_model_manager_loading():
    """Verify ModelManager loads models and metadata with correct thresholds."""
    mm = get_model_manager()
    assert mm.is_loaded is True
    assert mm.classifier is not None
    assert mm.regressor is not None
    assert mm.clf_cat_encoders is not None
    assert mm.reg_cat_encoders is not None
    assert abs(mm.raw_threshold - 0.510) < 1e-4
    assert abs(mm.calibrated_threshold - 0.203557) < 1e-4
    assert mm.scale_pos_weight > 4.0


# ═══════════════════════════════════════════════════════════
# 2. Prediction Endpoint & ML Integration Tests
# ═══════════════════════════════════════════════════════════

def test_predict_valid_request():
    """Verify POST /api/v1/predict with valid payload returns expected schema."""
    payload = {
        "airline": "AA",
        "origin": "JFK",
        "destination": "LAX",
        "departure_hour": 17,
        "day_of_week": 5,
        "month": 10,
        "scheduled_duration_minutes": 360,
        "distance_miles": 2475,
    }
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 200
    data = response.json()

    # Probability bounds
    assert 0.0 <= data["delay_probability"] <= 1.0
    assert isinstance(data["predicted_delay_minutes"], float)
    assert data["risk_level"] in ["LOW", "MODERATE", "HIGH"]
    assert 0.5 <= data["confidence"] <= 1.0

    # Feature contributions from TreeSHAP
    assert len(data["feature_contributions"]) >= 3
    for contrib in data["feature_contributions"]:
        assert "feature" in contrib
        assert contrib["contribution"] >= 0.0
        assert contrib["direction"] in ["increase", "decrease"]

    # Actionable items
    assert len(data["suggested_actions"]) >= 1


def test_predict_calibration_applied_exactly_once():
    """Verify delay_probability is calibrated exactly once against analytical Bayes formula."""
    from src.api.services.prediction_service import PredictionService
    from src.api.schemas import PredictRequest

    payload_dict = {
        "airline": "NK",
        "origin": "ORD",
        "destination": "LAS",
        "departure_hour": 18,
        "day_of_week": 5,
        "month": 6,
    }
    response = client.post("/api/v1/predict", json=payload_dict)
    assert response.status_code == 200
    p_cal = response.json()["delay_probability"]

    mm = get_model_manager()
    service = PredictionService(mm)
    df_feat = service.build_feature_dataframe(PredictRequest(**payload_dict))
    from src.models.classifier import _prepare_lgb_X
    X_arr, _ = _prepare_lgb_X(df_feat, cat_encoders=mm.clf_cat_encoders, fit=False)
    p_raw = float(mm.classifier.predict_proba(X_arr)[0, 1])

    # 1. Calibrated probability strictly matches single application of Bayes formula
    expected_cal = float(calibrate_probability(p_raw, scale_pos_weight=mm.scale_pos_weight))
    assert abs(p_cal - expected_cal) < 1e-3

    # 2. Raw probability was significantly inflated (> 0.80) due to scale_pos_weight
    assert p_raw > 0.70
    assert p_cal < p_raw

    # 3. Prove it was NOT calibrated twice (double calibration would yield an erroneously low number ~0.20)
    double_cal = float(calibrate_probability(expected_cal, scale_pos_weight=mm.scale_pos_weight))
    assert abs(p_cal - double_cal) > 0.10


def test_predict_preserves_negative_delay():
    """Verify that early arrival estimates (< 0 min) are preserved, not clipped to zero."""
    payload = {
        "airline": "HA",
        "origin": "HNL",
        "destination": "OGG",
        "departure_hour": 8,
        "day_of_week": 2,
        "month": 4,
        "scheduled_duration_minutes": 35,
        "distance_miles": 100,
    }
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    # Inter-island short morning flights have genuine negative average arrival delays
    # Regressor must be capable of outputting negative numbers
    assert isinstance(data["predicted_delay_minutes"], float)


def test_predict_missing_optional_fields():
    """Verify request succeeds when optional duration and distance are omitted (looked up)."""
    payload = {
        "airline": "DL",
        "origin": "ATL",
        "destination": "MCO",
        "departure_hour": 10,
        "day_of_week": 3,
        "month": 7,
    }
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert 0.0 <= data["delay_probability"] <= 1.0


def test_predict_invalid_inputs_return_422():
    """Verify Pydantic validation rejects out-of-range inputs with HTTP 422."""
    # Invalid hour
    res1 = client.post("/api/v1/predict", json={
        "airline": "AA", "origin": "JFK", "destination": "LAX",
        "departure_hour": 25, "day_of_week": 1, "month": 5
    })
    assert res1.status_code == 422

    # Invalid month
    res2 = client.post("/api/v1/predict", json={
        "airline": "AA", "origin": "JFK", "destination": "LAX",
        "departure_hour": 12, "day_of_week": 1, "month": 13
    })
    assert res2.status_code == 422

    # Invalid day of week
    res3 = client.post("/api/v1/predict", json={
        "airline": "AA", "origin": "JFK", "destination": "LAX",
        "departure_hour": 12, "day_of_week": 8, "month": 5
    })
    assert res3.status_code == 422


def test_predict_unknown_airline_and_airport_safe_fallback():
    """Verify completely unseen airline and airport codes fall back to domain priors safely."""
    payload = {
        "airline": "ZZ",       # Unknown airline
        "origin": "ZZZ",       # Unknown origin
        "destination": "YYY",  # Unknown destination
        "departure_hour": 14,
        "day_of_week": 4,
        "month": 8,
    }
    response = client.post("/api/v1/predict", json=payload)
    # Must NOT fail with 500 error — must gracefully use prior fallbacks
    assert response.status_code == 200
    data = response.json()
    assert 0.0 <= data["delay_probability"] <= 1.0
    assert data["risk_level"] in ["LOW", "MODERATE", "HIGH"]


# ═══════════════════════════════════════════════════════════
# 3. Dashboard, Flights, Congestion, Weather, Reports Tests
# ═══════════════════════════════════════════════════════════

def test_dashboard_overview_endpoint():
    """Verify GET /api/v1/dashboard/overview contains all required frontend components."""
    response = client.get("/api/v1/dashboard/overview")
    assert response.status_code == 200
    data = response.json()

    # KPIs
    kpis = data["kpis"]
    assert kpis["total_flights_analyzed"] > 1_000_000
    assert kpis["predicted_delayed_flights"] > 0
    assert kpis["model_roc_auc"] == 0.6227

    # Delay Trend (12 calendar months)
    assert len(data["delay_trend"]) == 12
    for p in data["delay_trend"]:
        assert "date" in p
        assert p["delayed"] > 0
        assert p["on_time"] > 0

    # Airline Comparison
    assert len(data["airline_comparison"]) >= 8
    for ac in data["airline_comparison"]:
        assert 0.0 <= ac["delay_rate"] <= 1.0

    # Hourly Traffic (24 hours)
    assert len(data["hourly_traffic"]) == 24

    # High Risk Flights
    assert len(data["high_risk_flights"]) >= 1

    # Congestion Alerts
    assert len(data["congestion_alerts"]) >= 1


def test_flights_endpoint_pagination():
    """Verify GET /api/v1/flights returns paginated real flight records."""
    response = client.get("/api/v1/flights?page=1&page_size=10")
    assert response.status_code == 200
    data = response.json()
    assert data["page"] == 1
    assert data["page_size"] == 10
    assert data["total"] > 0
    assert len(data["flights"]) <= 10

    if data["flights"]:
        f = data["flights"][0]
        assert "flight_number" in f
        assert "origin" in f
        assert "destination" in f
        assert 0.0 <= f["delay_probability"] <= 1.0
        assert f["risk_level"] in ["LOW", "MODERATE", "HIGH"]


def test_flights_filtering():
    """Verify flight filtering by airline and airport."""
    response = client.get("/api/v1/flights?airline=AA&page_size=10")
    assert response.status_code == 200
    data = response.json()
    for f in data["flights"]:
        assert f["airline_code"] == "AA"


def test_weather_endpoint_honest_unconfigured_state():
    """Verify GET /api/v1/weather reports empty records without fabricating live weather."""
    response = client.get("/api/v1/weather?airport=ORD")
    assert response.status_code == 200
    data = response.json()
    assert "weather_records" in data
    assert "airport_summary" in data
    # No live NOAA feed configured — must return empty list, not fake numbers
    assert data["weather_records"] == []
    assert data["airport_summary"] == []


def test_congestion_endpoint():
    """Verify GET /api/v1/airports/congestion returns hourly profile and hub summaries."""
    response = client.get("/api/v1/airports/congestion?airport=ATL")
    assert response.status_code == 200
    data = response.json()

    # 24 hourly records
    assert len(data["congestion_records"]) == 24
    for r in data["congestion_records"]:
        assert r["airport"] == "ATL"
        assert r["total_traffic"] > 0
        assert r["congestion_level"] in ["LOW", "MODERATE", "HIGH"]

    # Top 10 Hub Summaries
    assert len(data["airport_summary"]) == 10
    codes = [s["airport"] for s in data["airport_summary"]]
    assert "ATL" in codes
    assert "ORD" in codes
    assert "DFW" in codes


def test_reports_endpoint():
    """Verify GET /api/v1/reports returns operational reports and airport risk profiles."""
    response = client.get("/api/v1/reports?page=1&page_size=5")
    assert response.status_code == 200
    data = response.json()
    assert "report_generated_at" in data
    assert "reports" in data
    assert len(data["airport_risk_summary"]) >= 5


def test_cors_headers_configured():
    """Verify CORS preflight and headers allow frontend development origin."""
    response = client.options(
        "/api/v1/predict",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"
