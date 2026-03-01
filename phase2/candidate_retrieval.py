from __future__ import annotations

from typing import Optional

import pandas as pd

from .preferences import UserPreferences


def filter_candidates(
    df: pd.DataFrame,
    preferences: UserPreferences,
    max_candidates: int = 200,
) -> pd.DataFrame:
    """
    Apply hard filters to narrow down the restaurant universe into a
    manageable candidate set.

    Filters include:
      - Location / place (substring match on the `location` column)
      - Minimum rating
      - Cuisine preferences (substring match on `cuisines`)
      - Price buckets

    The function returns at most `max_candidates` rows, prioritized by rating.
    """
    if df.empty:
        return df.copy()

    candidates = df.copy()

    # Filter by place (location substring match, case-insensitive).
    place = preferences.normalized_place()
    if place:
        mask_place = candidates["location"].str.lower().str.contains(place, na=False)
        candidates = candidates[mask_place]

    # Filter by minimum rating.
    if preferences.min_rating > 0:
        candidates = candidates[candidates["rating"] >= float(preferences.min_rating)]

    # Filter by cuisines (any-of match).
    cuisines = preferences.normalized_cuisines()
    if cuisines:
        cuisine_mask = False
        cuisines_series = candidates["cuisines"].astype(str).str.lower()
        for c in cuisines:
            cuisine_mask |= cuisines_series.str.contains(c, na=False)
        candidates = candidates[cuisine_mask]

    # Filter by price buckets.
    price_buckets = preferences.normalized_price_buckets()
    if price_buckets:
        candidates = candidates[
            candidates["price_bucket"].astype(str).str.lower().isin(price_buckets)
        ]

    if candidates.empty:
        return candidates

    # Prioritize by rating when trimming to max_candidates.
    candidates = candidates.sort_values(by="rating", ascending=False)

    if max_candidates is not None and max_candidates > 0:
        candidates = candidates.head(max_candidates)

    return candidates.reset_index(drop=True)

