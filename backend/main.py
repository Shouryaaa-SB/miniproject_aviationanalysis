"""
main.py — FastAPI Application Entry Point for FlightSense

FlightSense — AI-Powered Aviation Intelligence Platform (Predict Smarter. Fly Better.)
FastAPI Backend Service supporting React frontend integration.

Run with:
    uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""

import os
import logging
from contextlib import asynccontextmanager
from typing import List
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from src.api.dependencies import get_model_manager
from src.api.routes import api_router

DEFAULT_DEV_ORIGINS: List[str] = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]


def get_cors_origins() -> List[str]:
    """
    Build allowed CORS origins for local development and deployed frontends.
    Reads comma-separated CORS_ORIGINS (and optional FRONTEND_URL) from env.
    """
    origins = list(DEFAULT_DEV_ORIGINS)
    raw_extra = os.getenv("CORS_ORIGINS", "")
    frontend_url = os.getenv("FRONTEND_URL", "")
    for item in [*raw_extra.split(","), frontend_url]:
        cleaned = item.strip().rstrip("/")
        if cleaned and cleaned not in origins:
            origins.append(cleaned)
    return origins

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI Lifespan Context Manager.
    Pre-loads all machine learning models, categorical encoders, and historical
    lookups into memory once on application startup.
    """
    logger.info("Starting up FlightSense Aviation Intelligence API...")
    mm = get_model_manager()
    logger.info(
        f"Startup complete: Models loaded (Classifier: {mm.classifier is not None}, "
        f"Regressor: {mm.regressor is not None})"
    )
    yield
    logger.info("Shutting down FlightSense Aviation Intelligence API.")


app = FastAPI(
    title="FlightSense — AI-Powered Aviation Intelligence API",
    description=(
        "FlightSense (Predict Smarter. Fly Better.) — AI-Powered Aviation Intelligence Platform "
        "powered by LightGBM with calibrated probability estimation, L1 regression, and TreeSHAP explainability."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS configuration for local Vite dev servers and deployed frontends (CORS_ORIGINS)
allowed_origins = get_cors_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials="*" not in allowed_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include master API v1 router
app.include_router(api_router, prefix="/api/v1")


@app.get("/")
def root():
    """Root entrypoint linking to interactive documentation."""
    return {
        "name": "FlightSense — AI-Powered Aviation Intelligence API",
        "version": "1.0.0",
        "status": "operational",
        "docs_url": "/docs",
        "api_v1_prefix": "/api/v1",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
