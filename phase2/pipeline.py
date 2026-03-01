from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from phase1.config import DEFAULT_CLEANED_FILENAME, DEFAULT_DATA_DIR
from .candidate_retrieval import filter_candidates
from .preferences import UserPreferences
from .scoring import score_candidates


def _load_cleaned_dataset(path: Optional[Path] = None) -> pd.DataFrame:
    target_path = (
        Path(path)
        if path is not None
        else (DEFAULT_DATA_DIR / DEFAULT_CLEANED_FILENAME)
    )
    if not target_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {target_path}. "
            "Run the Phase 1 pipeline to generate it."
        )
    return pd.read_parquet(target_path)


def get_recommendations(
    preferences: UserPreferences,
    *,
    top_k: int = 10,
    df: Optional[pd.DataFrame] = None,
    cleaned_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Main Phase 2 entrypoint.

    Parameters
    ----------
    preferences:
        User preferences used for filtering and ranking restaurants.
    top_k:
        Number of top recommendations to return.
    df:
        Optional in-memory cleaned DataFrame (e.g., for tests). If provided,
        this is used directly instead of loading from disk.
    cleaned_path:
        Optional path to a cleaned dataset parquet file. Only used when `df`
        is not provided.

    Returns
    -------
    pd.DataFrame
        Top-N recommended restaurants with a `score` column, sorted in
        descending score order.
    """
    if df is None:
        df = _load_cleaned_dataset(cleaned_path)

    candidates = filter_candidates(df, preferences)

    # If filters are overly strict and we get no candidates, fall back to
    # the whole dataset so the user still sees something.
    if candidates.empty:
        candidates = df.copy()

    scored = score_candidates(candidates, preferences)

    if top_k is not None and top_k > 0:
        scored = scored.head(top_k)

    return scored.reset_index(drop=True)

