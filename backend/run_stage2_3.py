"""
run_stage2_3.py — Orchestrates Execution of Stage 2.3 for Project 131
Generates leakage-safe feature and target matrices for Train, Val, and Test partitions.
"""

import sys
import logging
from pathlib import Path

BACKEND_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(BACKEND_DIR))

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

from src.features.pipeline import run_stage2_3

if __name__ == "__main__":
    processed_dir = BACKEND_DIR / "data" / "processed"
    lookups_dir = processed_dir / "lookups"

    logger.info("Starting Stage 2.3 Feature Engineering Pipeline...")
    meta = run_stage2_3(processed_dir, lookups_dir)
    logger.info("\nExecution Summary:")
    for k, v in meta.items():
        if k != "feature_names":
            logger.info(f"  {k}: {v}")
