# Copilot / AI Agent Instructions for this repository

Short, actionable guidance so an AI coding agent can be productive immediately.

**Project Overview:**
- **High-level:** This repo implements an AI-powered restaurant recommender built as a sequence of phases (Phase 1..6). Data flows from Phase 1 ingestion -> Phase 2 candidate retrieval & scoring -> Phase 3 LLM refinement -> Phase 4 API -> Phase 5 frontend -> Phase 6 evaluation/logging.
- **Key directories:** `phase1/`, `phase2/`, `phase3/`, `phase4/`, `phase5/`, `phase6/`, and `tests/`.

**Entrypoints & conventions:**
- Each phase exposes a small, testable entrypoint:
  - Phase 1: `phase1.pipeline.run_phase1_pipeline(limit_rows=None, output_dir=None)` persists a cleaned Parquet at `phase1/config.py`'s `DEFAULT_DATA_DIR / DEFAULT_CLEANED_FILENAME`.
  - Phase 2: `phase2.pipeline.get_recommendations(preferences, top_k=..., df=None, cleaned_path=None)` — accepts an in-memory `df` for tests.
  - Phase 3: `phase3.pipeline.generate_llm_recommendations(preferences, candidates, top_k=..., llm_client=None)` — LLM calls are abstracted behind `phase3.client.LLMClient`.
  - Phase 4: `phase4.api.create_app()` returns a FastAPI app; tests use `app.dependency_overrides` to replace I/O and network dependencies.

**Testing & development workflow:**
- Use a virtualenv and `requirements.txt`:
  - PowerShell (repo root):
    - `python -m venv .venv`
    - `& .venv\Scripts\Activate.ps1`
    - `pip install -r requirements.txt`
- Run test subset during edits: `pytest tests/test_phase4_api.py::test_recommendations_endpoint_returns_llm_enhanced_results -q`.
- Tests avoid network/disk I/O by overriding dependencies:
  - Replace dataset loading by `app.dependency_overrides[get_cleaned_dataframe] = _make_cleaned_dataframe`.
  - Replace real Grok client by overriding `get_llm_client` with a fake `LLMClient` (see `tests/test_phase4_api.py`).

**Patterns to follow when editing code:**
- Keep functions small and side-effect free where possible — the repo prefers dependency injection so tests can replace I/O and network clients.
- When adding network calls, add a small abstract interface (subclass of `phase3.client.LLMClient`) and ensure tests can inject a fake.
- Persisted data for Phase 1 should use the `DEFAULT_DATA_DIR` and `DEFAULT_CLEANED_FILENAME` constants from `phase1/config.py` — prefer Parquet.

**LLM / Secrets handling:**
- Real LLM access is via `phase3.client.GrokClient` and `phase3.config.GrokConfig.from_env()` which reads `GROK_API_KEY` from env. Do not hardcode secrets; tests must mock `LLMClient`.

**API specifics and examples:**
- The FastAPI endpoint is implemented in `phase4.api.recommend`. It follows this flow:
 1. Load cleaned DataFrame via dependency `get_cleaned_dataframe()` (can raise HTTP 500 if missing).
 2. Call Phase 2 `get_recommendations(...)` for algorithmic candidates.
 3. Call Phase 3 `generate_llm_recommendations(...)` to refine and attach LLM metadata.
 4. Return `RecommendationsResponse` built from `phase4.schemas`.

**Files to inspect for examples and familiar patterns:**
- `README.md` — project overview and test instructions.
- `phase1/pipeline.py`, `phase1/data_ingestion.py`, `phase1/data_cleaning.py` — dataset ingestion and cleaning conventions.
- `phase2/pipeline.py`, `phase2/candidate_retrieval.py`, `phase2/scoring.py`, `phase2/preferences.py` — filtering/ranking pattern.
- `phase3/client.py`, `phase3/pipeline.py`, `phase3/prompts.py` — LLM abstraction, prompt construction, and response parsing.
- `phase4/api.py`, `phase4/schemas.py` and `tests/test_phase4_api.py` — FastAPI dependency override pattern for tests.

**What to avoid / common pitfalls:**
- Don't call the real Grok API in tests or CI; use the `LLMClient` abstraction and override `get_llm_client` in tests.
- If a change needs the cleaned dataset, prefer injecting an in-memory DataFrame in the call (pass `df=`) instead of relying on disk state.

**Quick commands** (PowerShell):
```
& .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q
```

If anything here is unclear or you want me to expand on specific phase internals (for example exact functions in `phase2.scoring` or the prompt format in `phase3.prompts`), tell me which area and I will add short, focused examples.
