"""
flights.py — Flight Records & Pagination Route
GET /api/v1/flights
"""

from fastapi import APIRouter, Depends, Query
from typing import Optional
from src.api.schemas import FlightsResponse
from src.api.dependencies import ModelManager, get_model_manager
from src.api.services.data_service import DataService

router = APIRouter(tags=["Flights"])


@router.get("/flights", response_model=FlightsResponse)
def get_flights(
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(50, ge=1, le=200, description="Items per page"),
    date_from: Optional[str] = Query(None, description="Start date (YYYY-MM-DD)"),
    date_to: Optional[str] = Query(None, description="End date (YYYY-MM-DD)"),
    airline: Optional[str] = Query(None, description="Filter by IATA airline code"),
    origin: Optional[str] = Query(None, description="Filter by IATA origin airport code"),
    destination: Optional[str] = Query(None, description="Filter by IATA destination airport code"),
    risk_level: Optional[str] = Query(None, description="Filter by risk category (LOW, MODERATE, HIGH)"),
    sort_by: Optional[str] = Query(None, description="Field to sort by"),
    sort_order: Optional[str] = Query("asc", description="Sort order ('asc' or 'desc')"),
    search: Optional[str] = Query(None, description="Search flight number, airline, or airport"),
    mm: ModelManager = Depends(get_model_manager),
) -> FlightsResponse:
    """
    Returns paginated flight records with delay risk predictions and factor annotations.
    """
    service = DataService(mm)
    return service.get_flights(
        page=page,
        page_size=page_size,
        date_from=date_from,
        date_to=date_to,
        airline=airline,
        origin=origin,
        destination=destination,
        risk_level=risk_level,
        sort_by=sort_by,
        sort_order=sort_order,
        search=search,
    )
