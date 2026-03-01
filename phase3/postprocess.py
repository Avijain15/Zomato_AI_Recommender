from __future__ import annotations

import json
from typing import Any, Dict, List

import pandas as pd


def parse_llm_response(raw_text: str) -> List[Dict[str, Any]]:
    """
    Parse the raw JSON text returned by the LLM into a list of recommendation
    dictionaries.

    The function is intentionally strict for now: it expects a valid JSON
    object with a "recommendations" key.
    
    It also handles markdown code blocks (```json ... ```) that some LLMs
    (like Gemini) may wrap the response in.
    """
    # Remove markdown code block wrappers if present
    text = raw_text.strip()
    if text.startswith("```"):
        # Extract content between ``` markers
        lines = text.split("\n")
        # Remove first line (opening ```) and last line (closing ```)
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines)
    
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM response is not valid JSON: {raw_text!r}") from exc

    if not isinstance(payload, dict) or "recommendations" not in payload:
        raise ValueError(
            f"LLM response JSON is missing 'recommendations' key: {payload!r}"
        )

    recs = payload["recommendations"]
    if not isinstance(recs, list):
        raise ValueError(
            f"'recommendations' must be a list, got {type(recs).__name__}"
        )

    return [r for r in recs if isinstance(r, dict)]


def merge_recommendations(
    candidates: pd.DataFrame, llm_recs: List[Dict[str, Any]]
) -> pd.DataFrame:
    """
    Merge the structured LLM recommendations back into the candidate DataFrame.

    - Only restaurants that exist in the candidates (by exact name match) are
      included; hallucinated names are ignored.
    - The output order follows the LLM's recommendation order.
    - Additional columns are attached:
        - llm_reason
        - llm_best_for
        - llm_score
        - llm_rank
    """
    if candidates.empty or not llm_recs:
        return candidates.copy()

    lookup = {
        str(name): idx
        for idx, name in enumerate(candidates["restaurant_name"].astype(str))
    }

    rows = []
    for rank, rec in enumerate(llm_recs, start=1):
        name = rec.get("restaurant_name")
        if name is None:
            continue
        idx = lookup.get(str(name))
        if idx is None:
            # Ignore hallucinated restaurants that are not in the candidate set.
            continue

        row = candidates.iloc[[idx]].copy()
        row = row.assign(
            llm_reason=rec.get("why_recommended", ""),
            llm_best_for=rec.get("best_for", ""),
            llm_score=rec.get("score"),
            llm_rank=rank,
        )
        rows.append(row)

    if not rows:
        # If the LLM output is unusable, fall back to the original candidates.
        return candidates.copy()

    merged = pd.concat(rows, ignore_index=True)
    return merged

