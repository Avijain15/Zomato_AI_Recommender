from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from phase2.preferences import UserPreferences
from .config import DEFAULT_LOG_DIR, DEFAULT_LOG_FILENAME


def build_recommendation_event(
    preferences: UserPreferences,
    algo_recs: pd.DataFrame,
    llm_recs: Optional[pd.DataFrame] = None,
    *,
    request_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build a structured event describing a single recommendation run.

    This is intentionally compact so it can be logged as a single JSON line.
    """
    algo_top = (
        algo_recs["restaurant_name"].astype(str).head(5).tolist()
        if not algo_recs.empty and "restaurant_name" in algo_recs.columns
        else []
    )

    llm_top = (
        llm_recs["restaurant_name"].astype(str).head(5).tolist()
        if llm_recs is not None
        and not llm_recs.empty
        and "restaurant_name" in llm_recs.columns
        else []
    )

    event: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": request_id,
        "preferences": {
            "place": preferences.place,
            "min_rating": preferences.min_rating,
            "cuisines": list(preferences.cuisines),
            "price_buckets": list(preferences.price_buckets),
            "vibe_text": preferences.vibe_text,
        },
        "algo": {
            "num_recommendations": int(len(algo_recs)),
            "top_restaurants": algo_top,
        },
        "llm": {
            "num_recommendations": int(len(llm_recs)) if llm_recs is not None else 0,
            "top_restaurants": llm_top,
        },
    }
    return event


def write_event_to_log(
    event: Dict[str, Any],
    log_dir: Path = DEFAULT_LOG_DIR,
    filename: str = DEFAULT_LOG_FILENAME,
) -> Path:
    """
    Append a single JSON-serialized event to the log file.

    Returns the path of the log file that was written.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / filename
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")
    return path

