from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from .config import DEFAULT_CLEANED_FILENAME, DEFAULT_DATA_DIR
from .data_cleaning import clean_zomato_dataframe
from .data_ingestion import load_zomato_dataset


def run_phase1_pipeline(
    limit_rows: Optional[int] = None,
    output_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """
    End-to-end Phase 1 pipeline:
        1. Load the Zomato dataset from Hugging Face.
        2. Clean and normalize it into a consistent schema.
        3. Persist a cleaned Parquet file (optional, but enabled by default).

    Parameters
    ----------
    limit_rows:
        If provided, only process the first `limit_rows` rows. This is mainly
        intended for tests and local development.
    output_dir:
        Optional directory in which to save the cleaned dataset as a Parquet
        file named `zomato_cleaned.parquet`. If omitted, the default Phase 1
        data directory is used.

    Returns
    -------
    pd.DataFrame
        The cleaned Zomato DataFrame.
    """
    raw_df = load_zomato_dataset(limit_rows=limit_rows)
    cleaned_df = clean_zomato_dataframe(raw_df)

    target_dir = Path(output_dir) if output_dir is not None else DEFAULT_DATA_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    cleaned_path = target_dir / DEFAULT_CLEANED_FILENAME
    cleaned_df.to_parquet(cleaned_path, index=False)

    return cleaned_df

