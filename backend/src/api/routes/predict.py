"""
predict.py — Real-Time Flight Delay Prediction Route
POST /api/v1/predict
"""

from fastapi import APIRouter, Depends, HTTPException, status
import logging
from src.api.schemas import PredictRequest, PredictResponse
from src.api.dependencies import ModelManager, get_model_manager
from src.api.services.prediction_service import PredictionService

router = APIRouter(tags=["Prediction"])
logger = logging.getLogger(__name__)


@router.post("/predict", response_model=PredictResponse)
def predict_flight_delay(
    payload: PredictRequest,
    mm: ModelManager = Depends(get_model_manager),
) -> PredictResponse:
    """
    Predicts probability of arrival delay (>15 min) and expected delay duration in minutes.
    Applies calibrated LightGBM classification and L1 regression, returning TreeSHAP
    feature contributions and actionable mitigations.
    """
    try:
        service = PredictionService(mm)
        return service.predict(payload)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e),
        )
    except Exception as e:
        logger.error(f"Prediction failed for request {payload}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error: {str(e)}",
        )
