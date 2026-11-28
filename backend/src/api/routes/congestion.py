"""
congestion.py — Airport Congestion Intelligence Route
GET /api/v1/airports/congestion
"""

from fastapi import APIRouter, Depends, Query
from typing import Optional
from src.api.schemas import CongestionResponse
from src.api.dependencies import ModelManager, get_model_manager
from src.api.services.data_service import DataService

router = APIRouter(tags=["Congestion"])


@router.get("/airports/congestion", response_model=CongestionResponse)
def get_airport_congestion(
    airport: Optional[str] = Query(None, description="IATA airport code (default 'ATL')"),
    date_from: Optional[str] = Query(None, description="Start date (YYYY-MM-DD)"),
    date_to: Optional[str] = Query(None, description="End date (YYYY-MM-DD)"),
    mm: ModelManager = Depends(get_model_manager),
) -> CongestionResponse:
    """
    Returns scheduled airport departure/arrival traffic densities, hourly congestion
    indicators, and major hub operational benchmarks.
    """
    service = DataService(mm)
    return service.get_congestion(airport=airport, date_from=date_from, date_to=date_to)
