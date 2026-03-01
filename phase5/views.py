from __future__ import annotations

import os
from pathlib import Path
from typing import List

import pandas as pd
from fastapi import Depends, FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

# Load environment variables from phase3/.env
env_file = Path(__file__).parent.parent / "phase3" / ".env"
if env_file.exists():
    with open(env_file, "r") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                value = value.strip().strip('"').strip("'")
                if key and value:
                    os.environ[key] = value

from phase2.preferences import UserPreferences
from phase3.client import LLMClient
from phase4.api import create_app, get_cleaned_dataframe, get_llm_client
from phase4.schemas import RecommendationItem
from phase3.pipeline import generate_llm_recommendations
from phase2.pipeline import get_recommendations as phase2_get_recommendations


templates = Jinja2Templates(directory="phase5/templates")


def _parse_comma_separated(value: str) -> List[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def create_frontend_app() -> FastAPI:
    """
    Create a FastAPI application that includes both the JSON API (Phase 4)
    and a simple HTML frontend for interacting with it (Phase 5).
    """
    app = create_app()

    # helper to compute dropdown options from the cleaned dataframe
    def _get_options(df: pd.DataFrame) -> tuple[list[str], list[str]]:
        # locations are unique location column values
        locs = sorted(df['location'].dropna().astype(str).unique())
        # cuisines are comma-separated; split them
        raw = df['cuisines'].dropna().astype(str)
        cats: set[str] = set()
        for entry in raw:
            for part in entry.split(','):
                cats.add(part.strip())
        cuisines_list = sorted(cats)
        return locs, cuisines_list

    @app.get("/", response_class=HTMLResponse)
    async def home(request: Request) -> HTMLResponse:
        # build dropdown options from dataset
        df = get_cleaned_dataframe()
        locations, cuisines = _get_options(df)
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "results": [],
                "form": {
                    "place": "",
                    "min_rating": 0.0,
                    "cuisines": "",
                    "price_buckets": "",
                    "vibe_text": "",
                    "top_k": 5,
                },
                "locations": locations,
                "cuisine_options": cuisines,
            },
        )

    @app.post("/search", response_class=HTMLResponse)
    async def search(
        request: Request,
        place: str = Form(""),
        min_rating: float = Form(0.0),
        cuisines: List[str] = Form([]),
        price_buckets: str = Form(""),
        vibe_text: str = Form(""),
        top_k: int = Form(5),
        df: pd.DataFrame = Depends(get_cleaned_dataframe),
        llm_client: LLMClient = Depends(get_llm_client),
    ) -> HTMLResponse:
        """
        Handle form submissions from the frontend and render recommendations.
        """
        prefs = UserPreferences(
            place=place or None,
            min_rating=min_rating,
            cuisines=_parse_comma_separated(",".join(cuisines)),
            price_buckets=_parse_comma_separated(price_buckets),
            vibe_text=vibe_text or None,
        )

        # Phase 2: algorithmic recommendation.
        algo_recs = phase2_get_recommendations(
            prefs,
            top_k=max(top_k * 3, top_k),
            df=df,
        )

        # Phase 3: LLM refinement.
        llm_recs = generate_llm_recommendations(
            preferences=prefs,
            candidates=algo_recs,
            top_k=top_k,
            llm_client=llm_client,
        )

        results: List[RecommendationItem] = []

        # compute dropdown options again for rendering after search
        df = df  # already provided by dependency
        locations, cuisines = _get_options(df)
        if llm_recs.empty:
            for _, row in algo_recs.iterrows():
                results.append(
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
                )
        else:
            for _, row in llm_recs.iterrows():
                results.append(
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
                )

        form_state = {
            "place": place,
            "min_rating": min_rating,
            "cuisines": ",".join(cuisines),
            "price_buckets": price_buckets,
            "vibe_text": vibe_text,
            "top_k": top_k,
        }

        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "results": results,
                "form": form_state,
                "locations": locations,
                "cuisine_options": cuisines,
            },
        )

    return app


# Create the app instance at module level for uvicorn to find it
app = create_frontend_app()

