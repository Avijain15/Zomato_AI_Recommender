from __future__ import annotations

from pathlib import Path

import pandas as pd

from phase2.pipeline import get_recommendations
from phase2.preferences import UserPreferences


def _make_mock_cleaned_dataframe() -> pd.DataFrame:
    """
    Construct a small synthetic cleaned dataset compatible with the Phase 1
    schema. This avoids external dependencies (like Hugging Face datasets)
    and keeps tests fast and deterministic.
    """
    data = {
        "restaurant_name": [
            "La Piazza",
            "Spice Route",
            "Burger Hub",
            "Curry Corner",
        ],
        "location": [
            "Indiranagar, Bangalore",
            "Indiranagar, Bangalore",
            "Koramangala, Bangalore",
            "Indiranagar, Bangalore",
        ],
        "cuisines": [
            "Italian, Pizza",
            "Asian, Thai, Chinese",
            "Fast Food, Burgers",
            "Indian, North Indian, Curry",
        ],
        "average_cost_for_two": [1500.0, 1200.0, 600.0, 800.0],
        "rating": [4.8, 4.5, 3.9, 4.2],
        "price_bucket": ["premium", "high", "medium", "medium"],
        "combined_text": [
            "La Piazza | Indiranagar | Italian, Pizza",
            "Spice Route | Indiranagar | Asian, Thai, Chinese",
            "Burger Hub | Koramangala | Fast Food, Burgers",
            "Curry Corner | Indiranagar | Indian, North Indian, Curry",
        ],
    }
    return pd.DataFrame(data)


def test_get_recommendations_ranks_best_match_highest() -> None:
    """
    End-to-end test of Phase 2 recommendation logic using a synthetic dataset.

    The test verifies that:
      - Filtering by place, cuisine, price bucket, and rating works as
        expected.
      - The restaurant that best matches the user's preferences receives the
        highest score and appears at the top of the recommendation list.
    """
    df = _make_mock_cleaned_dataframe()

    prefs = UserPreferences(
        place="Indiranagar",
        min_rating=4.0,
        cuisines=["Italian", "Pizza"],
        price_buckets=["high", "premium"],
        vibe_text="date night",
    )

    recs = get_recommendations(prefs, top_k=3, df=df)

    # We expect at least one recommendation.
    assert not recs.empty, "Expected non-empty recommendations."

    # All recommendations should respect the minimum rating constraint.
    assert (recs["rating"] >= prefs.min_rating).all()

    # All recommendations should be located in the requested place.
    assert recs["location"].str.contains("Indiranagar", case=False).all()

    # The top recommendation should be the best Italian option in Indiranagar.
    top_name = recs.iloc[0]["restaurant_name"]
    assert top_name == "La Piazza"

    # Score values should be present and sorted in descending order.
    assert "score" in recs.columns
    scores = recs["score"].tolist()
    assert scores == sorted(scores, reverse=True)

