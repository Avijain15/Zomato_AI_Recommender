from __future__ import annotations

from typing import Optional

import pandas as pd

from phase2.preferences import UserPreferences
from .client import LLMClient, GrokClient
from .postprocess import merge_recommendations, parse_llm_response
from .prompts import build_system_prompt, build_user_prompt


def generate_llm_recommendations(
    preferences: UserPreferences,
    candidates: pd.DataFrame,
    *,
    top_k: int = 10,
    llm_client: Optional[LLMClient] = None,
) -> pd.DataFrame:
    """
    Phase 3 entrypoint: refine a set of candidate restaurants using an LLM.

    Parameters
    ----------
    preferences:
        Structured user preferences.
    candidates:
        Candidate restaurants (typically the output of Phase 2 scoring).
    top_k:
        Number of final recommendations to request from the LLM.
    llm_client:
        Optional LLM client instance; if omitted, a `GrokClient` will be used.
        Tests should provide a fake implementation to avoid real network calls.

    Returns
    -------
    pd.DataFrame
        A DataFrame of final recommendations with LLM metadata columns
        (`llm_reason`, `llm_best_for`, `llm_score`, `llm_rank`), ordered by
        LLM preference.
    """
    if candidates.empty:
        return candidates.copy()

    client: LLMClient = llm_client or GrokClient()

    system_prompt = build_system_prompt()
    user_prompt = build_user_prompt(
        preferences=preferences, candidates=candidates, top_k=top_k
    )

    raw_text = client.generate(system_prompt=system_prompt, user_prompt=user_prompt)
    llm_recs = parse_llm_response(raw_text)
    merged = merge_recommendations(candidates, llm_recs)

    # If the LLM output was valid but returned more than requested, trim here.
    if not merged.empty and top_k is not None and top_k > 0:
        merged = merged.head(top_k)

    return merged

