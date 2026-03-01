from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from phase2.preferences import UserPreferences


def _cuisine_match_mask(
    recs: pd.DataFrame, preferences: UserPreferences
) -> Optional[pd.Series]:
    if not preferences.cuisines or "cuisines" not in recs.columns:
        return None

    preferred = [c.strip().lower() for c in preferences.cuisines if c.strip()]
    if not preferred:
        return None

    series = recs["cuisines"].astype(str).str.lower()
    mask = False
    for c in preferred:
        mask |= series.str.contains(c, na=False)
    return mask


def _price_match_mask(
    recs: pd.DataFrame, preferences: UserPreferences
) -> Optional[pd.Series]:
    if not preferences.price_buckets or "price_bucket" not in recs.columns:
        return None

    preferred = {b.strip().lower() for b in preferences.price_buckets if b.strip()}
    if not preferred:
        return None

    return recs["price_bucket"].astype(str).str.lower().isin(preferred)


def compute_basic_metrics(
    preferences: UserPreferences,
    recs: pd.DataFrame,
) -> Dict[str, float]:
    """
    Compute simple, interpretable metrics for a set of recommendations:

    - avg_rating: mean rating of returned restaurants.
    - coverage_rating: fraction of recs with rating >= min_rating.
    - cuisine_match_rate: fraction of recs that match at least one preferred cuisine.
    - price_alignment_rate: fraction of recs whose price_bucket matches preferences.

    These metrics are intended for offline evaluation and monitoring dashboards.
    """
    if recs.empty:
        return {
            "avg_rating": 0.0,
            "coverage_rating": 0.0,
            "cuisine_match_rate": 0.0,
            "price_alignment_rate": 0.0,
        }

    ratings = pd.to_numeric(recs.get("rating", np.nan), errors="coerce")
    ratings = ratings.fillna(0.0)

    avg_rating = float(ratings.mean()) if len(ratings) else 0.0

    if preferences.min_rating > 0:
        coverage_rating = float(
            (ratings >= float(preferences.min_rating)).mean()
        )
    else:
        coverage_rating = 1.0

    cuisine_mask = _cuisine_match_mask(recs, preferences)
    if cuisine_mask is not None and len(cuisine_mask):
        cuisine_match_rate = float(cuisine_mask.mean())
    else:
        cuisine_match_rate = 0.0

    price_mask = _price_match_mask(recs, preferences)
    if price_mask is not None and len(price_mask):
        price_alignment_rate = float(price_mask.mean())
    else:
        price_alignment_rate = 0.0

    return {
        "avg_rating": avg_rating,
        "coverage_rating": coverage_rating,
        "cuisine_match_rate": cuisine_match_rate,
        "price_alignment_rate": price_alignment_rate,
    }

