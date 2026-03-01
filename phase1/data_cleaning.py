from __future__ import annotations

import re
from typing import Iterable, Optional

import numpy as np
import pandas as pd


def _infer_column(df: pd.DataFrame, candidates: Iterable[str], field_name: str) -> str:
    """
    Infer the actual column name in `df` that corresponds to a logical field.

    We try a list of candidate names (case-insensitive) and return the first match.
    Raises a ValueError if no suitable column is found.
    """
    lower_to_original = {c.lower(): c for c in df.columns}
    for cand in candidates:
        col = lower_to_original.get(str(cand).lower())
        if col is not None:
            return col
    raise ValueError(f"Could not infer column for required field '{field_name}'.")


def _parse_rating(value: object) -> Optional[float]:
    """Parse ratings that may look like '4.2/5', 'NEW', '-', etc. into floats."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None

    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip().lower()
    if text in {"new", "-", "nan", ""}:
        return None

    match = re.search(r"(\d+(\.\d+)?)", text)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None

    return None


def _parse_cost(value: object) -> Optional[float]:
    """
    Parse cost fields like '500', '1,200', '₹800', '800.0', etc. into a float.
    Returns None when cost cannot be parsed.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None

    text = str(value)
    # Remove everything except digits and decimal separator.
    cleaned = re.sub(r"[^\d.]", "", text)
    if not cleaned:
        return None

    try:
        return float(cleaned)
    except ValueError:
        return None


def _bucket_price(numeric_cost: Optional[float], price_range: Optional[float]) -> str:
    """
    Derive a coarse price bucket label from either numeric cost or price_range.

    Buckets:
        - 'low'
        - 'medium'
        - 'high'
        - 'premium'
    """
    if price_range is not None and not np.isnan(price_range):
        # Zomato-style price_range is usually 1–4; map directly if available.
        pr = int(price_range)
        if pr <= 1:
            return "low"
        if pr == 2:
            return "medium"
        if pr == 3:
            return "high"
        return "premium"

    if numeric_cost is None or np.isnan(numeric_cost):
        # Fallback when cost is unknown.
        return "medium"

    if numeric_cost < 400:
        return "low"
    if numeric_cost < 800:
        return "medium"
    if numeric_cost < 1500:
        return "high"
    return "premium"


def clean_zomato_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and normalize the raw Zomato dataset into a consistent schema.

    The returned DataFrame is guaranteed to contain the following columns:
        - restaurant_name (str)
        - location (str)
        - cuisines (str)
        - average_cost_for_two (float)
        - rating (float)
        - price_bucket (str: {low, medium, high, premium})
        - combined_text (str)  # useful for semantic search / embeddings later
    """
    if df.empty:
        raise ValueError("Input DataFrame is empty; nothing to clean.")

    df = df.copy()

    # Infer key columns from a variety of common Zomato schemas.
    name_col = _infer_column(df, ["name", "restaurant_name", "res_name"], "restaurant_name")
    location_col = _infer_column(df, ["location", "city", "listed_in(city)"], "location")
    cuisines_col = _infer_column(df, ["cuisines", "cuisine"], "cuisines")
    rating_col = _infer_column(df, ["rate", "rating", "aggregate_rating"], "rating")

    # Price can be expressed in multiple ways; gracefully handle absence.
    price_col: Optional[str] = None
    for candidates in (
        ["approx_cost(for two people)", "approx_cost(for two people) "],
        ["average_cost_for_two"],
        ["cost", "price", "price_range"],
    ):
        try:
            price_col = _infer_column(df, candidates, "price")
            break
        except ValueError:
            continue

    # Build the normalized frame.
    cleaned = pd.DataFrame()

    cleaned["restaurant_name"] = (
        df[name_col].astype(str).str.strip().replace({"": np.nan})
    )
    cleaned["location"] = (
        df[location_col].astype(str).str.strip().replace({"": np.nan})
    )
    cleaned["cuisines"] = (
        df[cuisines_col].astype(str).str.strip().replace({"": np.nan})
    )

    # Parse numeric rating.
    ratings = df[rating_col].apply(_parse_rating).astype(float)
    # Replace missing ratings with the median of available ratings, or 0.0 if none.
    if ratings.notna().any():
        median_rating = float(ratings.dropna().median())
    else:
        median_rating = 0.0
    ratings = ratings.fillna(median_rating)
    cleaned["rating"] = ratings

    # Parse numeric cost, if we discovered a price column.
    if price_col is not None:
        numeric_cost = df[price_col].apply(_parse_cost).astype(float)
        cleaned["average_cost_for_two"] = numeric_cost
    else:
        cleaned["average_cost_for_two"] = np.nan

    # Optional separate price_range column if present (for bucketing).
    price_range_series: Optional[pd.Series] = None
    possible_price_range_cols = ["price_range"]
    for cand in possible_price_range_cols:
        try:
            pr_col = _infer_column(df, [cand], "price_range")
            price_range_series = pd.to_numeric(df[pr_col], errors="coerce")
            break
        except ValueError:
            continue

    # Compute price bucket.
    if price_range_series is not None:
        buckets = [
            _bucket_price(cost, pr)
            for cost, pr in zip(
                cleaned["average_cost_for_two"].tolist(),
                price_range_series.tolist(),
            )
        ]
    else:
        buckets = [
            _bucket_price(cost, None)
            for cost in cleaned["average_cost_for_two"].tolist()
        ]

    cleaned["price_bucket"] = buckets

    # Fill missing textual fields with a neutral placeholder.
    cleaned["restaurant_name"] = cleaned["restaurant_name"].fillna("Unknown Restaurant")
    cleaned["location"] = cleaned["location"].fillna("Unknown Location")
    cleaned["cuisines"] = cleaned["cuisines"].fillna("Unknown")

    # Derive combined text field for future semantic search / embeddings.
    cleaned["combined_text"] = (
        cleaned["restaurant_name"]
        + " | "
        + cleaned["location"]
        + " | "
        + cleaned["cuisines"]
    )

    # Drop exact duplicates based on name + location to keep data tidy.
    cleaned = cleaned.drop_duplicates(subset=["restaurant_name", "location"]).reset_index(
        drop=True
    )

    return cleaned

