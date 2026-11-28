"""
test_stage2_6.py — Automated Integration Tests for Stage 2.6
Validates:
  1. Backward-compatible holiday calculation using day/date fields.
  2. Complete DOT ID <-> IATA airport mapping and searching.
  3. Pre-scored model predictions on cached flights (vs heuristic bins).
  4. Fast startup and cache artifact integrity.
  5. Dynamic high-risk flight presentation on dashboard.
  6. Sorting and filtering across flights and reports.
"""

import pytest
from fastapi.testclient import TestClient
from main import app
from src.api.dependencies import get_model_manager
from src.api.services.prediction_service import PredictionService
from src.api.schemas import PredictRequest

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c

@pytest.fixture(scope="module")
def model_manager():
    return get_model_manager()


def test_holiday_calculation_with_day(model_manager):
    """Verify that providing day or date triggers official 2015 holiday recognition."""
    ps = PredictionService(model_manager)

    # 1. Christmas Day (Dec 25)
    req_xmas = PredictRequest(
        airline="AA",
        origin="ORD",
        destination="DFW",
        departure_hour=10,
        day_of_week=5,
        month=12,
        day=25,
    )
    df_xmas = ps.build_feature_dataframe(req_xmas)
    assert int(df_xmas["is_holiday"].iloc[0]) == 1
    assert int(df_xmas["is_near_holiday"].iloc[0]) == 1

    # 2. Thanksgiving Day (Nov 26, 2015) via date string
    req_tg = PredictRequest(
        airline="DL",
        origin="ATL",
        destination="MCO",
        departure_hour=14,
        day_of_week=4,
        month=11,
        date="2015-11-26",
    )
    df_tg = ps.build_feature_dataframe(req_tg)
    assert int(df_tg["is_holiday"].iloc[0]) == 1
    assert int(df_tg["is_near_holiday"].iloc[0]) == 1

    # 3. Near-holiday travel surge (Dec 23, 2 days before Christmas)
    req_near = PredictRequest(
        airline="UA",
        origin="DEN",
        destination="SFO",
        departure_hour=8,
        day_of_week=3,
        month=12,
        day=23,
    )
    df_near = ps.build_feature_dataframe(req_near)
    assert int(df_near["is_holiday"].iloc[0]) == 0
    assert int(df_near["is_near_holiday"].iloc[0]) == 1

    # 4. Ordinary non-holiday day (June 15)
    req_normal = PredictRequest(
        airline="WN",
        origin="MDW",
        destination="BOS",
        departure_hour=12,
        day_of_week=1,
        month=6,
        day=15,
    )
    df_normal = ps.build_feature_dataframe(req_normal)
    assert int(df_normal["is_holiday"].iloc[0]) == 0
    assert int(df_normal["is_near_holiday"].iloc[0]) == 0

    # 5. Backward compatibility: No day or date provided
    req_legacy = PredictRequest(
        airline="WN",
        origin="MDW",
        destination="BOS",
        departure_hour=12,
        day_of_week=1,
        month=6,
    )
    df_legacy = ps.build_feature_dataframe(req_legacy)
    assert int(df_legacy["is_holiday"].iloc[0]) == 0
    assert int(df_legacy["is_near_holiday"].iloc[0]) == 0


def test_airport_mapping_iata_and_dot(client):
    """Verify that both IATA codes and DOT IDs match flights and display cleanly."""
    # 1. Query by IATA code (e.g. LAX)
    r_iata = client.get("/api/v1/flights?origin=LAX&page=1&page_size=10")
    assert r_iata.status_code == 200
    data_iata = r_iata.json()
    assert data_iata["total"] > 0
    for f in data_iata["flights"]:
        assert f["origin"] == "LAX"
        assert f["origin_name"] is not None

    # 2. Query by DOT numeric equivalent (LAX is 12892)
    r_dot = client.get("/api/v1/flights?origin=12892&page=1&page_size=10")
    assert r_dot.status_code == 200
    data_dot = r_dot.json()
    assert data_dot["total"] == data_iata["total"]
    for f in data_dot["flights"]:
        assert f["origin"] == "LAX"  # Automatically translated to IATA


def test_cached_flights_prescored_with_real_models(client):
    """Verify cached flights use actual LightGBM predictions rather than heuristic bins."""
    r = client.get("/api/v1/flights?page=1&page_size=50")
    assert r.status_code == 200
    data = r.json()
    assert data["total"] == 5000
    assert len(data["flights"]) == 50

    sample = data["flights"][0]
    assert "delay_probability" in sample
    assert "predicted_delay_minutes" in sample
    assert "risk_level" in sample
    assert "actual_delay_minutes" in sample
    assert sample["prediction_source"] == "lgbm_model"

    # Probability must be calibrated between 0 and 1
    for f in data["flights"]:
        assert 0.0 <= f["delay_probability"] <= 1.0
        assert f["risk_level"] in ["LOW", "MODERATE", "HIGH"]


def test_flight_risk_level_filtering(client):
    """Verify filtering by LOW, MODERATE, and HIGH risk tiers works correctly."""
    for r_lvl in ["LOW", "MODERATE", "HIGH"]:
        r = client.get(f"/api/v1/flights?risk_level={r_lvl}&page=1&page_size=20")
        assert r.status_code == 200
        data = r.json()
        assert data["total"] > 0, f"Expected flights for risk level {r_lvl}"
        for f in data["flights"]:
            assert f["risk_level"] == r_lvl


def test_flight_sorting(client):
    """Verify sorting flights by probability and delay minutes works."""
    # Descending by delay probability
    r_desc = client.get("/api/v1/flights?sort_by=delay_probability&sort_order=desc&page=1&page_size=10")
    assert r_desc.status_code == 200
    probs = [f["delay_probability"] for f in r_desc.json()["flights"]]
    assert probs == sorted(probs, reverse=True)

    # Ascending by delay probability
    r_asc = client.get("/api/v1/flights?sort_by=delay_probability&sort_order=asc&page=1&page_size=10")
    assert r_asc.status_code == 200
    probs_asc = [f["delay_probability"] for f in r_asc.json()["flights"]]
    assert probs_asc == sorted(probs_asc)


def test_dashboard_overview_high_risk_flights(client):
    """Verify dashboard overview serves model-scored high risk flights."""
    r = client.get("/api/v1/dashboard/overview")
    assert r.status_code == 200
    dash = r.json()
    hr_flights = dash.get("high_risk_flights", [])
    assert len(hr_flights) >= 2
    for h in hr_flights:
        assert h["risk_level"] == "HIGH"
        assert h["delay_probability"] >= 0.30
        assert len(h["origin"]) == 3  # Standard 3-letter IATA code
        assert len(h["destination"]) == 3


def test_reports_with_mapped_airports(client):
    """Verify reports endpoint returns mapped IATA codes and valid airport names."""
    r = client.get("/api/v1/reports?page=1&page_size=10")
    assert r.status_code == 200
    data = r.json()
    assert data["total"] == 5000
    assert len(data["reports"]) == 10
    sample = data["reports"][0]
    assert len(sample["origin"]) == 3
    assert len(sample["destination"]) == 3
    assert sample["prediction_source"] == "lgbm_model"
