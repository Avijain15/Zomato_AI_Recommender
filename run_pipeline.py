#!/usr/bin/env python
"""
Quick script to run the full recommendation pipeline end-to-end.
Loads GROK_API_KEY from phase3/.env before running phases 1-3.
"""

import os
import sys
from pathlib import Path

# Load environment variables from phase3/.env
env_file = Path(__file__).parent / "phase3" / ".env"
if env_file.exists():
    with open(env_file, "r") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                # Remove quotes and extra whitespace
                value = value.strip().strip('"').strip("'")
                if key and value:
                    os.environ[key] = value
                    if key == "GROK_API_KEY":
                        print(f"[DEBUG] Loaded {key}: {value[:20]}..." if len(value) > 20 else f"[DEBUG] Loaded {key}: {value}")

# Verify at least one API key is set
grok_key = os.getenv("GROK_API_KEY", "").strip()
google_key = os.getenv("GOOGLE_API_KEY", "").strip()

if not google_key or "your-google" in google_key.lower():
    print("WARNING: GOOGLE_API_KEY not set. Will use Grok if available.", file=sys.stderr)
    if not grok_key or "your-actual" in grok_key.lower():
        print("ERROR: Neither GROK_API_KEY nor GOOGLE_API_KEY is configured.", file=sys.stderr)
        print("Please edit phase3/.env and add your API key:", file=sys.stderr)
        print("  - For Google Gemini: GOOGLE_API_KEY=your-key", file=sys.stderr)
        print("  - For Grok: GROK_API_KEY=your-key", file=sys.stderr)
        sys.exit(1)

# Now run the pipeline
from phase1.pipeline import run_phase1_pipeline
from phase2.pipeline import get_recommendations
from phase3.pipeline import generate_llm_recommendations
from phase2.preferences import UserPreferences
from phase3.client import GeminiClient

try:
    print("Step 1: Running Phase 1 (data ingestion & cleaning)...")
    df1 = run_phase1_pipeline(limit_rows=100)
    print(f"  [OK] Loaded {len(df1)} restaurants")

    print("\nStep 2: Running Phase 2 (filtering & scoring)...")
    prefs = UserPreferences(
        place="Bangalore",
        min_rating=4.0,
        cuisines=["Italian", "Indian"],
        price_buckets=["medium", "premium"],
        vibe_text="dinner",
    )
    recs = get_recommendations(prefs, top_k=5, df=df1)
    print(f"  [OK] Found {len(recs)} candidates")

    print("\nStep 3: Running Phase 3 (LLM refinement with Google Gemini)...")
    # Use Google Gemini API
    llm_client = GeminiClient(api_key=google_key)
    final = generate_llm_recommendations(prefs, recs, top_k=3, llm_client=llm_client)
    print(f"  [OK] LLM refined to {len(final)} recommendations\n")

    print("=" * 80)
    print("FINAL RECOMMENDATIONS:")
    print("=" * 80)
    print(final[["restaurant_name", "rating", "llm_reason"]])
    
except Exception as e:
    print(f"\nERROR during pipeline execution:\n{type(e).__name__}: {e}", file=sys.stderr)
    sys.exit(1)
