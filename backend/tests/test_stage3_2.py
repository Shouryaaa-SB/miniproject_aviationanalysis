"""
test_stage3_2.py — Stage 3.2 Full Feature Functionality Regression Suite

Verifies all confirmed Stage 3.2 fixes across API endpoints, reference metadata,
filtering/searching/sorting/CSV exports, DOT/IATA airport normalization, strict
validation, TreeSHAP display names, deduplicated risk factors, and diverse
multi-scenario predictions.
"""

import csv
import io
import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_metadata_endpoint(client):
    resp = client.get("/api/v1/metadata")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["airlines"]) == 14
    assert len(body["airports"]) == 322
    airline_codes = {a["code"] for a in body["airlines"]}
    airport_codes = {a["code"] for a in body["airports"]}
    assert {"AA", "DL", "UA", "WN", "HA", "NK"}.issubset(airline_codes)
    assert {"ATL", "ORD", "DFW", "DEN", "LAX", "BOS", "HNL"}.issubset(airport_codes)


def test_flights_concatenated_search_and_no_utc_z(client):
    resp = client.get("/api/v1/flights", params={"search": "WN2900", "page_size": 25})
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] >= 1
    assert len(body["flights"]) >= 1
    for f in body["flights"]:
        assert "WN2900" in f["flight_number"]
        assert f["airline_code"] == "WN"
        assert not f["departure_time"].endswith("Z")


def test_flights_sorting_and_date_filter(client):
    dep_sorted = client.get(
        "/api/v1/flights",
        params={"sort_by": "departure_time", "sort_order": "asc", "page_size": 40},
    )
    assert dep_sorted.status_code == 200
    times = [f["departure_time"] for f in dep_sorted.json()["flights"]]
    assert len(times) == 40
    assert times == sorted(times)

    flt_sorted = client.get(
        "/api/v1/flights",
        params={"sort_by": "flight_number", "sort_order": "asc", "page_size": 40},
    )
    assert flt_sorted.status_code == 200
    nums = [f["flight_number"] for f in flt_sorted.json()["flights"]]
    assert len(nums) == 40

    date_filt = client.get(
        "/api/v1/flights",
        params={"date_from": "2015-10-01", "date_to": "2015-10-01", "page_size": 50},
    )
    assert date_filt.status_code == 200
    d_body = date_filt.json()
    assert 0 < d_body["total"] < 5000
    assert all(f["departure_time"].startswith("2015-10-01") for f in d_body["flights"])


def test_dashboard_overview_filters_and_integrity(client):
    base = client.get("/api/v1/dashboard/overview")
    assert base.status_code == 200
    b = base.json()
    assert b["kpis"]["total_flights_analyzed"] == 5714008
    assert b["kpis"]["model_roc_auc"] == pytest.approx(0.6227, abs=1e-4)
    assert len(b["high_risk_flights"]) == 6
    assert len(b["hourly_traffic"]) == 24
    assert b["weather_alerts"] == []
    assert len(b["congestion_alerts"]) > 0
    assert all(not f["departure_time"].endswith("Z") for f in b["high_risk_flights"])

    wn = client.get("/api/v1/dashboard/overview", params={"airline": "WN"})
    assert wn.status_code == 200
    w = wn.json()
    assert 0 < w["kpis"]["total_flights_analyzed"] < b["kpis"]["total_flights_analyzed"]
    assert all(ac["airline_code"] == "WN" for ac in w["airline_comparison"])

    june = client.get(
        "/api/v1/dashboard/overview",
        params={"date_from": "2015-06-01", "date_to": "2015-06-30"},
    )
    assert june.status_code == 200
    j = june.json()
    assert 0 < j["kpis"]["total_flights_analyzed"] < b["kpis"]["total_flights_analyzed"]


def test_congestion_hubs_non_top10_and_dot_id(client):
    ord_resp = client.get("/api/v1/airports/congestion", params={"airport": "ORD"})
    atl_resp = client.get("/api/v1/airports/congestion", params={"airport": "ATL"})
    bos_resp = client.get("/api/v1/airports/congestion", params={"airport": "BOS"})
    dot_resp = client.get("/api/v1/airports/congestion", params={"airport": "13930"})

    assert ord_resp.status_code == 200
    assert atl_resp.status_code == 200
    assert bos_resp.status_code == 200
    assert dot_resp.status_code == 200

    ord_body = ord_resp.json()
    atl_body = atl_resp.json()
    bos_body = bos_resp.json()
    dot_body = dot_resp.json()

    assert len(ord_body["congestion_records"]) == 24
    assert all(r["airport"] == "ORD" for r in ord_body["congestion_records"])
    assert ord_body["congestion_records"] != atl_body["congestion_records"]

    # Outside top 10 hubs must still populate records AND appear in airport_summary
    assert len(bos_body["congestion_records"]) == 24
    assert all(r["airport"] == "BOS" for r in bos_body["congestion_records"])
    assert any(s["airport"] == "BOS" and s["avg_daily_traffic"] > 0 for s in bos_body["airport_summary"])

    # DOT 13930 resolves to ORD
    assert dot_body["congestion_records"] == ord_body["congestion_records"]


def test_reports_dynamic_summary_and_csv(client):
    all_rep = client.get("/api/v1/reports", params={"page_size": 20}).json()
    wn_rep = client.get("/api/v1/reports", params={"airline": "WN", "page_size": 20}).json()

    assert 0 < wn_rep["total"] < all_rep["total"]
    all_ord = next(s for s in all_rep["airport_risk_summary"] if s["airport"] == "ORD")
    wn_ord = next(s for s in wn_rep["airport_risk_summary"] if s["airport"] == "ORD")
    assert (wn_ord["high_risk_count"] + wn_ord["moderate_risk_count"] + wn_ord["low_risk_count"]) < (
        all_ord["high_risk_count"] + all_ord["moderate_risk_count"] + all_ord["low_risk_count"]
    )

    csv_resp = client.get(
        "/api/v1/reports",
        params={"airline": "WN", "page_size": 25, "format": "csv"},
    )
    assert csv_resp.status_code == 200
    assert "text/csv" in csv_resp.headers["content-type"]
    rows = list(csv.reader(io.StringIO(csv_resp.text)))
    assert rows[0] == [
        "Flight", "Airline", "Origin", "Destination", "Departure",
        "Delay Prob", "Est. Delay (min)", "Risk", "Factors",
    ]
    assert 1 < len(rows) <= 26
    assert all(r[1] == "WN" for r in rows[1:])


@pytest.mark.parametrize(
    "payload",
    [
        {"airline": " ", "origin": "ORD", "destination": "DFW", "departure_hour": 10, "day_of_week": 1, "month": 6},
        {"airline": "AA", "origin": "  ", "destination": "DFW", "departure_hour": 10, "day_of_week": 1, "month": 6},
        {"airline": "AA", "origin": "ORD", "destination": "ORD", "departure_hour": 10, "day_of_week": 1, "month": 6},
        {"airline": "AA", "origin": "13930", "destination": "ORD", "departure_hour": 10, "day_of_week": 1, "month": 6},
        {"airline": "AA", "origin": "ORD", "destination": "DFW", "departure_hour": 10, "day_of_week": 1, "month": 2, "day": 31},
        {"airline": "AA", "origin": "ORD", "destination": "DFW", "departure_hour": 10, "day_of_week": 1, "month": 6, "date": "2015-02-30"},
        {"airline": "AA", "origin": "ORD", "destination": "DFW", "departure_hour": 10, "day_of_week": 1, "month": 6, "date": "not-a-date"},
        {"airline": "AA", "origin": "ORD", "destination": "DFW", "departure_hour": 10, "day_of_week": 1, "month": 6, "distance_miles": -10},
        {"airline": "AA", "origin": "ORD", "destination": "DFW", "departure_hour": 10, "day_of_week": 1, "month": 6, "airport_traffic": 0},
    ],
)
def test_predict_invalid_inputs_return_422(client, payload):
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 422


def test_predict_dot_iata_equivalence_and_shap_readability(client):
    iata_payload = {
        "airline": "AA",
        "origin": "ORD",
        "destination": "DFW",
        "departure_hour": 10,
        "day_of_week": 1,
        "month": 6,
    }
    dot_payload = {
        "airline": "AA",
        "origin": "13930",
        "destination": "11298",
        "departure_hour": 10,
        "day_of_week": 1,
        "month": 6,
    }
    r1 = client.post("/api/v1/predict", json=iata_payload)
    r2 = client.post("/api/v1/predict", json=dot_payload)
    assert r1.status_code == 200
    assert r2.status_code == 200
    b1, b2 = r1.json(), r2.json()
    assert b1 == b2

    raw_keys = {"hist_delay_rate", "sched_dep", "sched_arr", "month_sin", "hour_sin", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT"}
    for fc in b1["feature_contributions"]:
        assert not any(k in fc["feature"] for k in raw_keys)

    # Deduplicated factors + accurate non-rush wording at hour=10
    factors = b1["major_risk_factors"]
    assert len(factors) == len(set(factors))
    assert not any("Peak departure hour" in f for f in factors)


def test_predict_diverse_scenarios_and_unseen_entities(client):
    scenarios = [
        {"airline": "AA", "origin": "ORD", "destination": "DFW", "departure_hour": 18, "day_of_week": 5, "month": 6, "day": 19},
        {"airline": "HA", "origin": "HNL", "destination": "KOA", "departure_hour": 6, "day_of_week": 3, "month": 2, "day": 11},
        {"airline": "NK", "origin": "LAS", "destination": "EWR", "departure_hour": 21, "day_of_week": 5, "month": 11, "day": 25},
        {"airline": "DL", "origin": "ATL", "destination": "BOS", "departure_hour": 17, "day_of_week": 4, "month": 12, "day": 24},
        {"airline": "WN", "origin": "DEN", "destination": "PHX", "departure_hour": 14, "day_of_week": 2, "month": 7, "airport_traffic": 140},
        {"airline": "ZZ", "origin": "XXX", "destination": "YYY", "departure_hour": 12, "day_of_week": 3, "month": 5, "distance_miles": 650, "scheduled_duration_minutes": 110},
    ]
    probs = []
    for s in scenarios:
        resp = client.post("/api/v1/predict", json=s)
        assert resp.status_code == 200
        data = resp.json()
        assert 0.0 <= data["delay_probability"] <= 1.0
        assert data["risk_level"] in {"LOW", "MODERATE", "HIGH"}
        assert isinstance(data["predicted_delay_minutes"], (int, float))
        assert len(data["feature_contributions"]) > 0
        probs.append(data["delay_probability"])

    assert max(probs) - min(probs) > 0.05


def test_weather_endpoint_remains_empty_truthfully(client):
    resp = client.get("/api/v1/weather")
    assert resp.status_code == 200
    body = resp.json()
    assert body["weather_records"] == []
    assert body["airport_summary"] == []
