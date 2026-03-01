from __future__ import annotations

from pathlib import Path

import pandas as pd

from phase1.pipeline import run_phase1_pipeline
from phase1.config import DEFAULT_CLEANED_FILENAME


def test_phase1_pipeline_end_to_end(tmp_path: Path) -> None:
    """
    Comprehensive end-to-end test for Phase 1.

    This test:
      - Runs the Phase 1 pipeline on a subset of the Zomato dataset.
      - Verifies that the cleaned DataFrame has the expected schema.
      - Ensures key fields contain non-null, normalized values.
      - Confirms that a cleaned Parquet artifact is written to disk.
    """
    # Limit rows for faster test execution while still exercising the full pipeline.
    cleaned_df: pd.DataFrame = run_phase1_pipeline(limit_rows=500, output_dir=tmp_path)

    # Basic sanity checks.
    assert not cleaned_df.empty, "Cleaned DataFrame should not be empty."

    required_columns = {
        "restaurant_name",
        "location",
        "cuisines",
        "average_cost_for_two",
        "rating",
        "price_bucket",
        "combined_text",
    }
    missing = required_columns.difference(cleaned_df.columns)
    assert not missing, f"Cleaned DataFrame is missing expected columns: {missing}"

    # Rating should be numeric and non-null.
    assert cleaned_df["rating"].notna().all(), "Ratings must not contain null values."
    assert cleaned_df["rating"].dtype.kind in {"i", "u", "f"}, "Ratings must be numeric."

    # Price bucket should only contain known bucket labels.
    valid_buckets = {"low", "medium", "high", "premium"}
    assert set(cleaned_df["price_bucket"].unique()).issubset(
        valid_buckets
    ), "Unexpected values found in price_bucket."

    # Combined text should be non-empty strings.
    assert (
        cleaned_df["combined_text"].astype(str).str.len() > 0
    ).all(), "combined_text should contain non-empty strings."

    # Confirm that the parquet artifact is written to the requested directory.
    artifact_path = tmp_path / DEFAULT_CLEANED_FILENAME
    assert artifact_path.exists(), "Expected cleaned parquet file was not created."

