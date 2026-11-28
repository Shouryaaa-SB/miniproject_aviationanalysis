"""
weather.py — Airport Weather Intelligence Route
GET /api/v1/weather
"""

from fastapi import APIRouter, Depends, Query
from typing import Optional
from src.api.schemas import WeatherResponse
from src.api.dependencies import ModelManager, get_model_manager
from src.api.services.data_service import DataService

router = APIRouter(tags=["Weather"])


@router.get("/weather", response_model=WeatherResponse)
def get_weather(
    airport: Optional[str] = Query(None, description="IATA airport code (e.g. 'ORD')"),
    date_from: Optional[str] = Query(None, description="Start date (YYYY-MM-DD)"),
    date_to: Optional[str] = Query(None, description="End date (YYYY-MM-DD)"),
    mm: ModelManager = Depends(get_model_manager),
) -> WeatherResponse:
    """
    Returns airport weather observations and risk correlations.
    Strictly reports empty lists when external live NOAA weather feed is unconfigured.
    """
    service = DataService(mm)
    return service.get_weather(airport=airport, date_from=date_from, date_to=date_to)
