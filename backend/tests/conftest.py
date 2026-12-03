"""Shared dataset availability helpers for optional offline pipeline tests."""

from pathlib import Path
from typing import Iterable
import pytest

BACKEND_DIR = Path(__file__).parent.parent.resolve()


def require_dataset_files(
    paths: Iterable[Path],
    reason_prefix: str = "Optional dataset artifact(s) unavailable",
) -> None:
    """Skip the test cleanly if any required raw or intermediate file is absent."""
    missing = []
    for path in paths:
        if not path.exists():
            try:
                missing.append(str(path.relative_to(BACKEND_DIR)).replace("\\", "/"))
            except ValueError:
                missing.append(str(path))
    if missing:
        pytest.skip(f"{reason_prefix}: {', '.join(missing)}")
