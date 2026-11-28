"""
run_stage2_2.py — Orchestrates Execution of Stage 2.2 for Project 131
Runs chronological splitting on data/processed/completed_flights.parquet
and saves train.parquet, val.parquet, test.parquet.
"""

import sys
import logging
from pathlib import Path

BACKEND_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(BACKEND_DIR))

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

from src.preprocessing.splitter import run_stage2_2

if __name__ == "__main__":
    input_file = BACKEND_DIR / "data" / "processed" / "completed_flights.parquet"
    output_dir = BACKEND_DIR / "data" / "processed"

    logger.info("Starting Stage 2.2 Chronological Splitting...")
    summary = run_stage2_2(input_file, output_dir)
    logger.info("\nExecution Summary:")
    for k, v in summary.items():
        logger.info(f"  {k}: {v}")
