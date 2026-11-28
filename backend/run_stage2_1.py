"""
run_stage2_1.py — Orchestrates Execution of Stage 2.1 for Project 131
Runs data cleaning, status partitioning, target variable creation,
leakage quarantine, and saving to Parquet.
"""

import sys
import logging
from pathlib import Path

BACKEND_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(BACKEND_DIR))

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

from src.preprocessing.cleaner import run_stage2_1

if __name__ == "__main__":
    raw_dir = BACKEND_DIR / "data" / "raw"
    processed_dir = BACKEND_DIR / "data" / "processed"
    
    logger.info("Starting Stage 2.1 Preprocessing...")
    summary = run_stage2_1(raw_dir, processed_dir)
    logger.info("\nExecution Summary:")
    for k, v in summary.items():
        logger.info(f"  {k}: {v}")
