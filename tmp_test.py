import pandas as pd
from phase3.postprocess import merge_recommendations, parse_llm_response

# Mock candidates
candidates = pd.DataFrame([
    {"restaurant_name": "Test Restaurant", "location": "Test Area"}
])

# Mock LLM output
raw_json = """
{
  "recommendations": [
    {
      "restaurant_name": "Test Restaurant",
      "why_recommended": "It is awesome.",
      "best_for": "date night",
      "score": 0.95
    }
  ]
}
"""

recs = parse_llm_response(raw_json)
merged = merge_recommendations(candidates, recs)

print(f"Columns: {list(merged.columns)}")
row = merged.iloc[0]
for c in merged.columns:
    print(f"{c}: {repr(row.get(c))}")
