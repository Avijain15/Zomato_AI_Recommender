from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class PreferenceRequest(BaseModel):
    place: Optional[str] = Field(
        default=None, description="City or locality, e.g. 'Indiranagar'"
    )
    min_rating: float = Field(
        default=0.0, ge=0.0, le=5.0, description="Minimum acceptable rating (0-5)."
    )
    cuisines: List[str] = Field(
        default_factory=list,
        description="List of preferred cuisines, e.g. ['Italian', 'Indian'].",
    )
    price_buckets: List[str] = Field(
        default_factory=list,
        description="Desired price buckets among {'low', 'medium', 'high', 'premium'}.",
    )
    vibe_text: Optional[str] = Field(
        default=None,
        description="Optional free-text description of the occasion or vibe.",
    )
    top_k: int = Field(
        default=10,
        gt=0,
        description="Number of recommendations to return.",
    )


class RecommendationItem(BaseModel):
    restaurant_name: str
    location: str
    cuisines: str
    average_cost_for_two: Optional[float] = None
    rating: float
    price_bucket: str

    llm_reason: str
    llm_best_for: str
    llm_score: Optional[float] = None
    llm_rank: Optional[int] = None


class RecommendationsResponse(BaseModel):
    items: List[RecommendationItem]

