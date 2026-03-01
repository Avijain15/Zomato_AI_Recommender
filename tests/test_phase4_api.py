from __future__ import annotations

from typing import List

import pandas as pd
from fastapi.testclient import TestClient

from phase2.preferences import UserPreferences
from phase3.client import LLMClient
from phase4.api import create_app, get_cleaned_dataframe, get_llm_client


class FakeLLMClient(LLMClient):
    """
    Test double for the Phase 4 API that simulates Grok responses.
    """

    def __init__(self) -> None:
        self.calls: List[tuple[str, str]] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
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
            }
          ]
        }
        """


def _make_cleaned_dataframe() -> pd.DataFrame:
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


def test_recommendations_endpoint_returns_llm_enhanced_results() -> None:
    """
    End-to-end Phase 4 test hitting the HTTP API.

    It verifies that:
      - The /recommendations endpoint returns HTTP 200.
      - The response contains the requested number of recommendations.
      - The items correspond to both Phase 2 filtering and Phase 3 LLM ranking.
      - LLM-specific fields are present in the response payload.
    """
    app = create_app()

    # Override dependencies to avoid disk access and real network calls.
    app.dependency_overrides[get_cleaned_dataframe] = _make_cleaned_dataframe
    fake_llm = FakeLLMClient()
    app.dependency_overrides[get_llm_client] = lambda: fake_llm

    client = TestClient(app)

    payload = {
        "place": "Indiranagar",
        "min_rating": 4.0,
        "cuisines": ["Italian", "Indian"],
        "price_buckets": ["medium", "premium"],
        "vibe_text": "date night",
        "top_k": 2,
    }

    response = client.post("/recommendations", json=payload)
    assert response.status_code == 200

    body = response.json()
    assert "items" in body
    items = body["items"]
    assert len(items) == 2

    # Verify ordering and basic content.
    names = [item["restaurant_name"] for item in items]
    assert names == ["La Piazza", "Curry Corner"]

    for item in items:
        assert "llm_reason" in item and item["llm_reason"]
        assert "llm_best_for" in item and item["llm_best_for"]
        # rating and price_bucket should come directly from the cleaned dataset.
        assert "rating" in item
        assert "price_bucket" in item

