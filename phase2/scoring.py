from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from .preferences import UserPreferences


def _compute_cuisine_match_counts(
    cuisines_series: pd.Series, preferred_cuisines: List[str]
) -> pd.Series:
    if not preferred_cuisines:
        return pd.Series(0, index=cuisines_series.index, dtype=int)

    lower_cuisines = cuisines_series.astype(str).str.lower()
    counts = []
    for text in lower_cuisines:
        counts.append(
            sum(1 for c in preferred_cuisines if c in text)
        )
    return pd.Series(counts, index=cuisines_series.index, dtype=int)


def _compute_location_match(
    location_series: pd.Series, place: str | None
) -> pd.Series:
    if not place:
        return pd.Series(0.0, index=location_series.index, dtype=float)

    lower_locations = location_series.astype(str).str.lower()
    return lower_locations.str.contains(place, na=False).astype(float)


def score_candidates(
    df: pd.DataFrame,
    preferences: UserPreferences,
) -> pd.DataFrame:
    """
    Assign a numeric relevance score to each candidate restaurant.

    The score is a weighted combination of:
      - Normalized rating
      - Cuisine match count
      - Price bucket alignment
      - Location match

    The returned DataFrame includes an additional `score` column and is
    sorted in descending score order.
    """
    if df.empty:
        scored = df.copy()
        scored["score"] = []
        return scored

    scored = df.copy()

    # Normalized rating score (0–1).
    ratings = scored["rating"].astype(float)
    max_rating = float(ratings.max()) if not np.isnan(ratings.max()) else 0.0
    if max_rating > 0:
        rating_score = ratings / max_rating
    else:
        rating_score = pd.Series(0.0, index=ratings.index)

    # Cuisine match score (0–1).
    preferred_cuisines = preferences.normalized_cuisines()
    cuisine_counts = _compute_cuisine_match_counts(
        scored["cuisines"], preferred_cuisines
    )
    max_cuisine_count = cuisine_counts.max() if not cuisine_counts.empty else 0
    if max_cuisine_count > 0:
        cuisine_score = cuisine_counts.astype(float) / float(max_cuisine_count)
    else:
        cuisine_score = pd.Series(0.0, index=scored.index)

    # Price alignment score (0 or 1).
    preferred_buckets = set(preferences.normalized_price_buckets())
    if preferred_buckets:
        price_score = scored["price_bucket"].astype(str).str.lower().isin(
            preferred_buckets
        ).astype(float)
    else:
        price_score = pd.Series(0.5, index=scored.index, dtype=float)

    # Location match score (0 or 1).
    loc_score = _compute_location_match(
        scored["location"], preferences.normalized_place()
    )

    # Combine into final score.
    # Weights chosen heuristically; can be tuned later.
    scored["score"] = (
        0.5 * rating_score
        + 0.25 * cuisine_score
        + 0.15 * price_score
        + 0.10 * loc_score
    )

    scored = scored.sort_values(by="score", ascending=False).reset_index(drop=True)
    return scored

