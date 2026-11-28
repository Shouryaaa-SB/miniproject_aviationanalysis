"""
main.py — FastAPI Application Entry Point for Project 131

Predictive Aviation Analytics & Flight Delay Mitigation Engine
FastAPI Backend Service supporting React frontend integration.

Run with:
    uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.dependencies import get_model_manager
from src.api.routes import api_router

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
    logger.info("Starting up Project 131 Aviation Analytics API...")
    mm = get_model_manager()
    logger.info(
        f"Startup complete: Models loaded (Classifier: {mm.classifier is not None}, "
        f"Regressor: {mm.regressor is not None})"
    )
    yield
    logger.info("Shutting down Project 131 Aviation Analytics API.")


app = FastAPI(
    title="Predictive Aviation Analytics & Flight Delay Mitigation API",
    description=(
        "Production-grade flight delay prediction engine powered by LightGBM "
        "with calibrated probability estimation, L1 regression, and TreeSHAP explainability."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS configuration for local React + Vite development servers
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include master API v1 router
app.include_router(api_router, prefix="/api/v1")


@app.get("/")
def root():
    """Root entrypoint linking to interactive documentation."""
    return {
        "name": "Project 131 — Predictive Aviation Analytics API",
        "version": "1.0.0",
        "status": "operational",
        "docs_url": "/docs",
        "api_v1_prefix": "/api/v1",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
