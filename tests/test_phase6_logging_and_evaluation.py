from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from phase2.preferences import UserPreferences
from phase6.evaluation import compute_basic_metrics
from phase6.logging_utils import build_recommendation_event, write_event_to_log


def _make_recs_dataframe() -> pd.DataFrame:
    data = {
        "restaurant_name": ["La Piazza", "Curry Corner", "Burger Hub"],
        "location": [
            "Indiranagar, Bangalore",
            "Indiranagar, Bangalore",
            "Koramangala, Bangalore",
        ],
        "cuisines": [
            "Italian, Pizza",
            "Indian, North Indian, Curry",
            "Fast Food, Burgers",
        ],
        "average_cost_for_two": [1500.0, 800.0, 600.0],
        "rating": [4.8, 4.2, 3.5],
        "price_bucket": ["premium", "medium", "medium"],
    }
    return pd.DataFrame(data)


def test_logging_and_metrics_pipeline(tmp_path: Path) -> None:
    """
    Comprehensive Phase 6 test.

    Validates that:
      - A structured recommendation event can be built from preferences and
        recommendations.
      - The event is written as JSON to a log file.
      - Basic evaluation metrics are computed correctly.
    """
    prefs = UserPreferences(
        place="Indiranagar",
        min_rating=4.0,
        cuisines=["Italian", "Indian"],
        price_buckets=["medium", "premium"],
        vibe_text="date night",
    )
    algo_recs = _make_recs_dataframe()
    llm_recs = algo_recs.head(2)

    # Build and persist a log event.
    event = build_recommendation_event(
        preferences=prefs,
        algo_recs=algo_recs,
        llm_recs=llm_recs,
        request_id="test-request-123",
    )

    log_file = write_event_to_log(event, log_dir=tmp_path, filename="test.log")
    assert log_file.exists()

    # The log file should contain a single valid JSON line with expected keys.
    content = log_file.read_text(encoding="utf-8").strip()
    assert content
    parsed = json.loads(content)
    assert parsed["request_id"] == "test-request-123"
    assert parsed["preferences"]["place"] == "Indiranagar"
    assert parsed["algo"]["num_recommendations"] == 3
    assert parsed["llm"]["num_recommendations"] == 2

    # Compute evaluation metrics on the LLM recommendations.
    metrics = compute_basic_metrics(prefs, llm_recs)

    # Ratings: [4.8, 4.2] -> avg = 4.5
    assert abs(metrics["avg_rating"] - 4.5) < 1e-6
    # Both meet min_rating 4.0 -> coverage_rating = 1.0
    assert metrics["coverage_rating"] == 1.0
    # Both match at least one preferred cuisine -> cuisine_match_rate = 1.0
    assert metrics["cuisine_match_rate"] == 1.0
    # One 'premium' and one 'medium' vs preferred ['medium', 'premium'] -> 2/2
    assert metrics["price_alignment_rate"] == 1.0

