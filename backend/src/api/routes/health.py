"""
health.py — Health Check & Reference Metadata Routes
GET /api/v1/health
GET /api/v1/metadata
"""

from fastapi import APIRouter, Depends
from datetime import datetime, timezone
from src.api.schemas import HealthResponse, MetadataResponse
from src.api.dependencies import ModelManager, get_model_manager
from src.api.services.data_service import DataService

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check(mm: ModelManager = Depends(get_model_manager)) -> HealthResponse:
    """
    Returns API operational status, model loading state, and service metadata.
    """
    return HealthResponse(
        status="ok",
        model_loaded=mm.is_loaded,
        version="1.0.0",
        timestamp=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    )


@router.get("/metadata", response_model=MetadataResponse)
def get_reference_metadata(mm: ModelManager = Depends(get_model_manager)) -> MetadataResponse:
    """
    Returns all 14 airlines and 322 airports from raw reference metadata.
    """
    service = DataService(mm)
    return service.get_reference_metadata()
