"""
reports.py — Operational Delay Reports & Risk Summaries Route
GET /api/v1/reports
"""

import csv
import io
from fastapi import APIRouter, Depends, Query
from fastapi.responses import PlainTextResponse
from typing import Optional
from src.api.schemas import ReportsResponse
from src.api.dependencies import ModelManager, get_model_manager
from src.api.services.data_service import DataService

router = APIRouter(tags=["Reports"])


@router.get("/reports", response_model=ReportsResponse)
def get_operational_reports(
    date_from: Optional[str] = Query(None, description="Start date (YYYY-MM-DD)"),
    date_to: Optional[str] = Query(None, description="End date (YYYY-MM-DD)"),
    airline: Optional[str] = Query(None, description="Filter by IATA airline code"),
    origin: Optional[str] = Query(None, description="Filter by IATA origin airport code"),
    destination: Optional[str] = Query(None, description="Filter by IATA destination airport code"),
    risk_level: Optional[str] = Query(None, description="Filter by risk category (LOW, MODERATE, HIGH)"),
    search: Optional[str] = Query(None, description="Search flight number or airports"),
    sort_by: Optional[str] = Query(None, description="Field to sort by"),
    sort_order: Optional[str] = Query("asc", description="Sort order ('asc' or 'desc')"),
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(50, ge=1, le=200, description="Items per page"),
    format: Optional[str] = Query(None, description="Report export format (e.g. 'json', 'csv')"),
    mm: ModelManager = Depends(get_model_manager),
):
    """
    Returns high-risk operational flight records and airport risk profiles.
    Supports optional CSV export when format='csv'.
    """
    service = DataService(mm)
    resp = service.get_reports(
        date_from=date_from,
        date_to=date_to,
        airline=airline,
        origin=origin,
        destination=destination,
        risk_level=risk_level,
        search=search,
        sort_by=sort_by,
        sort_order=sort_order,
        page=page,
        page_size=page_size,
        format=format,
    )
    if format and format.strip().lower() == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "Flight", "Airline", "Origin", "Destination", "Departure",
            "Delay Prob", "Est. Delay (min)", "Risk", "Factors"
        ])
        for r in resp.reports:
            writer.writerow([
                r.flight_number,
                r.airline_code,
                r.origin,
                r.destination,
                r.departure_time,
                f"{r.delay_probability * 100:.1f}%",
                r.predicted_delay_minutes,
                r.risk_level,
                "; ".join(r.major_risk_factors),
            ])
        return PlainTextResponse(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=flightsense_report.csv"},
        )
    return resp
