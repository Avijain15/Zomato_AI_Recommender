from __future__ import annotations

from typing import List

import pandas as pd
from fastapi.testclient import TestClient

from phase3.client import LLMClient
from phase4.api import get_cleaned_dataframe, get_llm_client
from phase5.views import create_frontend_app


class FakeLLMClient(LLMClient):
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


def test_frontend_renders_form_and_results() -> None:
    """
    End-to-end Phase 5 test using the HTML frontend.

    Checks that:
      - The home page renders an HTML form.
      - Submitting the form yields an HTML page containing the expected
        restaurant names and LLM explanations.
    """
    app = create_frontend_app()

    # Override backend dependencies for a deterministic, fast test run.
    app.dependency_overrides[get_cleaned_dataframe] = _make_cleaned_dataframe
    fake_llm = FakeLLMClient()
    app.dependency_overrides[get_llm_client] = lambda: fake_llm

    client = TestClient(app)

    # 1. Home page renders and includes the form.
    home_resp = client.get("/")
    assert home_resp.status_code == 200
    home_html = home_resp.text
    assert "Zomato – AI Restaurant Recommendations" in home_html
    assert "<form" in home_html

    # 2. Submitting the form yields LLM-enhanced recommendations in the HTML.
    # For a multiple-select field, we send a list of values for cuisines.
    payload = {
        "place": "Indiranagar",
        "min_rating": "4.0",
        "cuisines": ["Italian", "Indian"],
        "price_buckets": "medium, premium",
        "vibe_text": "date night",
        "top_k": "2",
    }
    search_resp = client.post("/search", data=payload)
    assert search_resp.status_code == 200
    html = search_resp.text

    # The two LLM-recommended restaurants should appear in the rendered HTML.
    assert "La Piazza" in html
    assert "Curry Corner" in html
    assert "Excellent Italian food and perfect for a romantic evening." in html
    assert "Great Indian curries and close to the specified area." in html

