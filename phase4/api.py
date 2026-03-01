from __future__ import annotations

from typing import Callable

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException

from phase1.config import DEFAULT_CLEANED_FILENAME, DEFAULT_DATA_DIR
from phase2.pipeline import get_recommendations as phase2_get_recommendations
from phase2.preferences import UserPreferences
from phase3.client import GeminiClient, LLMClient
from phase3.pipeline import generate_llm_recommendations
from .schemas import PreferenceRequest, RecommendationItem, RecommendationsResponse


def get_cleaned_dataframe() -> pd.DataFrame:
    """
    Load the cleaned Zomato dataset produced by Phase 1.

    In tests this dependency is overridden to avoid disk and network I/O.
    """
    path = DEFAULT_DATA_DIR / DEFAULT_CLEANED_FILENAME
    if not path.exists():
        raise HTTPException(
            status_code=500,
            detail=(
                f"Cleaned dataset not found at {path}. "
                "Run the Phase 1 pipeline to generate it."
            ),
        )
    return pd.read_parquet(path)


def get_llm_client() -> LLMClient:
    """
    Default dependency that provides a Gemini client (Google AI Studio).

    Tests should override this with a fake implementation.
    """
    return GeminiClient()


def create_app() -> FastAPI:
    app = FastAPI(title="Zomato AI Restaurant Recommendation API", version="0.1.0")

    @app.post("/recommendations", response_model=RecommendationsResponse)
    def recommend(
        request: PreferenceRequest,
        df: pd.DataFrame = Depends(get_cleaned_dataframe),
        llm_client: LLMClient = Depends(get_llm_client),
    ) -> RecommendationsResponse:
        """
        Return restaurant recommendations based on user preferences.
        """
        prefs = UserPreferences(
            place=request.place,
            min_rating=request.min_rating,
            cuisines=request.cuisines,
            price_buckets=request.price_buckets,
            vibe_text=request.vibe_text,
        )

        # Phase 2: algorithmic candidate selection and scoring.
        algo_recs = phase2_get_recommendations(
            prefs,
            top_k=max(request.top_k * 3, request.top_k),
            df=df,
        )

        # Phase 3: LLM-powered refinement and explanation.
        llm_recs = generate_llm_recommendations(
            preferences=prefs,
            candidates=algo_recs,
            top_k=request.top_k,
            llm_client=llm_client,
        )

        if llm_recs.empty:
            # Fallback: return algorithmic recommendations without LLM metadata.
            items = [
                RecommendationItem(
                    restaurant_name=row["restaurant_name"],
                    location=row["location"],
                    cuisines=row["cuisines"],
                    average_cost_for_two=row.get("average_cost_for_two"),
                    rating=row["rating"],
                    price_bucket=row["price_bucket"],
                    llm_reason="",
                    llm_best_for="",
                    llm_score=None,
                    llm_rank=None,
                )
                for _, row in algo_recs.iterrows()
            ]
        else:
            items = [
                RecommendationItem(
                    restaurant_name=row["restaurant_name"],
                    location=row["location"],
                    cuisines=row["cuisines"],
                    average_cost_for_two=row.get("average_cost_for_two"),
                    rating=row["rating"],
                    price_bucket=row["price_bucket"],
                    llm_reason=row.get("llm_reason", ""),
                    llm_best_for=row.get("llm_best_for", ""),
                    llm_score=row.get("llm_score"),
                    llm_rank=row.get("llm_rank"),
                )
                for _, row in llm_recs.iterrows()
            ]

        return RecommendationsResponse(items=items)

    return app

