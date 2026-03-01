from __future__ import annotations

from textwrap import dedent
from typing import List

import pandas as pd

from phase2.preferences import UserPreferences


def build_system_prompt() -> str:
    """
    High-level system instructions for the Grok model.
    """
    return dedent(
        """
        You are an expert restaurant recommendation assistant.
        You must ONLY recommend restaurants that are provided in the candidate list.

        Given the user's preferences and a list of candidate restaurants from Zomato,
        pick the best options, explain why they are a good fit in a short, polite, and joyful tone, and output your
        answer STRICTLY as JSON with the following top-level key:

        {
          "recommendations": [
            {
              "restaurant_name": "<name exactly as in candidates>",
              "why_recommended": "<1-2 short, polite, and joyful sentences explaining the fit>",
              "best_for": "<short phrase such as 'date night', 'family dinner'>,
              "score": <number between 0 and 1 indicating your confidence>
            },
            ...
          ]
        }
        """
    ).strip()


def _serialize_candidates(df: pd.DataFrame, max_candidates: int) -> List[dict]:
    trimmed = df.head(max_candidates)
    cols = [
        "restaurant_name",
        "location",
        "cuisines",
        "average_cost_for_two",
        "rating",
        "price_bucket",
    ]
    available_cols = [c for c in cols if c in trimmed.columns]
    return trimmed[available_cols].to_dict(orient="records")


def build_user_prompt(
    preferences: UserPreferences,
    candidates: pd.DataFrame,
    max_candidates: int = 50,
    top_k: int = 10,
) -> str:
    """
    Construct the user prompt that will be sent to Grok.
    """
    pref_block = {
        "place": preferences.place,
        "min_rating": preferences.min_rating,
        "cuisines": preferences.cuisines,
        "price_buckets": preferences.price_buckets,
        "vibe_text": preferences.vibe_text,
        "top_k": top_k,
    }
    candidate_block = _serialize_candidates(candidates, max_candidates=max_candidates)

    # Use a compact, but still human-readable representation.
    return (
        "User preferences:\n"
        f"{pref_block}\n\n"
        "Candidate restaurants (JSON list):\n"
        f"{candidate_block}\n\n"
        "From these candidates, choose the best 'top_k' restaurants for the user "
        "and respond using the required JSON schema."
    )

