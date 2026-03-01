from __future__ import annotations

from pathlib import Path

# Default directory for Phase 6 log files.
DEFAULT_LOG_DIR: Path = Path(__file__).resolve().parent / "logs"
DEFAULT_LOG_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_LOG_FILENAME: str = "recommendations.log"

