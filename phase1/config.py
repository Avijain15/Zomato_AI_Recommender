from __future__ import annotations

from pathlib import Path

DATASET_NAME: str = "ManikaSaini/zomato-restaurant-recommendation"

# Default directory where Phase 1 will persist intermediate / cleaned data.
DEFAULT_DATA_DIR: Path = Path(__file__).resolve().parent / "data"
DEFAULT_DATA_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_CLEANED_FILENAME: str = "zomato_cleaned.parquet"

