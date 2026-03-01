Zomato – AI Restaurant Recommendation Service
============================================

This repository implements an AI-powered restaurant recommendation service using the
Zomato dataset from Hugging Face: `ManikaSaini/zomato-restaurant-recommendation`.

Phase 1 focuses on **data ingestion, cleaning, normalization, and basic feature
engineering** to prepare the dataset for downstream recommendation models and LLM
orchestration.

## Project Phases

- Phase 1: Data ingestion, cleaning, normalization, and feature preparation.
- Phase 2: Core recommendation engine (candidate retrieval and scoring).
- Phase 3: LLM orchestration with Grok for final ranking and explanations.
- Phase 4: Backend API for serving recommendations.
- Phase 5: Frontend UI for user interaction.

## Tech Stack (Phase 1)

- Python
- `datasets` for loading the Zomato dataset from Hugging Face.
- `pandas` for tabular data manipulation.
- `pyarrow` for efficient columnar storage (Parquet).
- `pytest` for testing.

## Getting Started (Phase 1)

1. Create a virtual environment and activate it.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run Phase 1 tests:

   ```bash
   pytest
   ```

This will download the Zomato dataset (on first run), run the Phase 1 data pipeline,
and validate the core ingestion and cleaning functionality.

## Running the Streamlit App

A Streamlit interface is now available alongside the FastAPI/HTML frontend. To launch it:

```powershell
& .venv\Scripts\Activate.ps1
streamlit run streamlit_app.py
```

The UI exposes the same preference fields and displays algorithmic or
LLM-refined recommendations.

**Note:** the Streamlit app (and the API) use Gemini by default, which
expects a `GOOGLE_API_KEY` environment variable. You can either export it
in your shell or put `GOOGLE_API_KEY=your_key` in `phase3/.env` – the
app automatically reads that file on startup.

The same configuration file is used by the Phase 5 frontend when launched
via `uvicorn`.

