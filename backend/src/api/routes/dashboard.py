"""
dashboard.py — Dashboard Overview Route
GET /api/v1/dashboard/overview
"""

from fastapi import APIRouter, Depends, Query
from typing import Optional
from src.api.schemas import DashboardOverview
from src.api.dependencies import ModelManager, get_model_manager
from src.api.services.data_service import DataService

router = APIRouter(tags=["Dashboard"])


@router.get("/dashboard/overview", response_model=DashboardOverview)
def get_dashboard_overview(
    date_from: Optional[str] = Query(None, description="Start date (YYYY-MM-DD)"),
    date_to: Optional[str] = Query(None, description="End date (YYYY-MM-DD)"),
    airline: Optional[str] = Query(None, description="Filter by IATA airline code"),
    mm: ModelManager = Depends(get_model_manager),
) -> DashboardOverview:
    """
    Returns executive aviation dashboard KPIs, delay trends, airline comparisons,
    hourly traffic distribution, and high-risk flights.
    """
    service = DataService(mm)
    return service.get_dashboard_overview(date_from=date_from, date_to=date_to, airline=airline)
