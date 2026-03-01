from __future__ import annotations

from typing import List

import pandas as pd

from phase2.preferences import UserPreferences
from phase3.client import LLMClient
from phase3.pipeline import generate_llm_recommendations


class FakeLLMClient(LLMClient):
    """
    Test double for the LLM client.

    It records the last system and user prompts it was called with and returns
    a fixed JSON payload representing LLM recommendations.
    """

    def __init__(self) -> None:
        self.calls: List[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        # Two valid restaurants from the candidate list plus one hallucinated entry.
        return """
        {
          "recommendations": [
            {
              "restaurant_name": "La Piazza",
              "why_recommended": "Excellent Italian food and perfect for a romantic evening.",
              "best_for": "date night",
              "score": 0.95
            },
            {
              "restaurant_name": "Curry Corner",
              "why_recommended": "Great Indian curries and close to the specified area.",
              "best_for": "family dinner",
              "score": 0.88
            },
            {
              "restaurant_name": "Imaginary Cafe",
              "why_recommended": "This restaurant does not actually exist in the candidates.",
              "best_for": "none",
              "score": 0.1
            }
          ]
        }
        """


def _make_candidate_dataframe() -> pd.DataFrame:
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


def test_generate_llm_recommendations_filters_and_orders_by_llm() -> None:
    """
    Comprehensive Phase 3 test.

    Validates that:
      - The orchestrator calls the LLM client with non-empty prompts.
      - The LLM's JSON response is parsed correctly.
      - Only restaurants that exist in the candidate DataFrame are returned.
      - The ordering of results follows the LLM recommendation order.
      - LLM metadata columns (reason, best_for, score, rank) are attached.
    """
    candidates = _make_candidate_dataframe()
    prefs = UserPreferences(
        place="Indiranagar",
        min_rating=4.0,
        cuisines=["Italian", "Indian"],
        price_buckets=["medium", "premium"],
        vibe_text="date night",
    )

    fake_llm = FakeLLMClient()
    recs = generate_llm_recommendations(
        preferences=prefs, candidates=candidates, top_k=5, llm_client=fake_llm
    )

    # LLM client was invoked exactly once with non-empty prompts.
    assert len(fake_llm.calls) == 1
    system_prompt, user_prompt = fake_llm.calls[0]
    assert system_prompt.strip()
    assert user_prompt.strip()

    # Only the two real restaurants from the JSON should be present;
    # "Imaginary Cafe" must be ignored as a hallucination.
    names = recs["restaurant_name"].tolist()
    assert names == ["La Piazza", "Curry Corner"]

    # Check LLM metadata columns presence and basic correctness.
    for col in ("llm_reason", "llm_best_for", "llm_score", "llm_rank"):
        assert col in recs.columns

    assert recs["llm_rank"].tolist() == [1, 2]
    assert all(isinstance(r, str) and r for r in recs["llm_reason"])

