"""
routes/__init__.py — Master API v1 Router Aggregator
"""

from fastapi import APIRouter
from src.api.routes.health import router as health_router
from src.api.routes.predict import router as predict_router
from src.api.routes.dashboard import router as dashboard_router
from src.api.routes.flights import router as flights_router
from src.api.routes.weather import router as weather_router
from src.api.routes.congestion import router as congestion_router
from src.api.routes.reports import router as reports_router

api_router = APIRouter()

api_router.include_router(health_router)
api_router.include_router(predict_router)
api_router.include_router(dashboard_router)
api_router.include_router(flights_router)
api_router.include_router(weather_router)
api_router.include_router(congestion_router)
api_router.include_router(reports_router)

__all__ = ["api_router"]
