"""Streamlit-based front end for the Zomato recommendation service.

Redesigned with modern Zomato-style UI:
- Wide layout with horizontal filter bar
- Restaurant cards in 3-column grid
- Zomato brand colors and custom CSS
- Hero header, loading spinner, result count, empty state

Run with:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import List
import os

# ── Load environment variables from .env files ──
env_files = [
    Path(__file__).parent / "phase3" / ".env",
    Path(__file__).parent.parent / "phase3" / ".env",
    Path.cwd() / "phase3" / ".env",
    Path.cwd() / ".env",
]
env_file = next((f for f in env_files if f.exists()), None)

if env_file:
    with open(env_file, "r") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                value = value.strip().strip('"').strip("'")
                if key and value and key not in os.environ:
                    os.environ[key] = value

import streamlit as st
import pandas as pd

from phase1.config import DEFAULT_DATA_DIR, DEFAULT_CLEANED_FILENAME
from phase2.preferences import UserPreferences
from phase2.pipeline import get_recommendations
from phase3.pipeline import generate_llm_recommendations


# ─── Custom CSS ────────────────────────────────────────────────────────────────

ZOMATO_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800;900&family=Poppins:wght@400;500;600;700&display=swap');

/* ── App background ── */
.stApp { background-color: #F8F8F8 !important; }
html, body { background-color: #F8F8F8 !important; font-family: 'Poppins', sans-serif !important; }

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 0 2rem 3rem !important; max-width: 1280px !important; }

/* ════════════════════════════════════════════════════════════
   FIX 1 — Selectbox / multiselect text visibility
   Force white background + dark text on all widget containers
   ════════════════════════════════════════════════════════════ */
div[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    border-color: #DEDEDE !important;
    border-radius: 8px !important;
}
/* Value / placeholder text */
div[data-baseweb="select"] span,
div[data-baseweb="select"] input {
    color: #1C1C1C !important;
}
/* Dropdown list */
ul[data-baseweb="menu"] { background: #FFFFFF !important; }
ul[data-baseweb="menu"] li {
    color: #1C1C1C !important;
    background: #FFFFFF !important;
}
ul[data-baseweb="menu"] li:hover {
    background: #FDECEA !important;
    color: #E23744 !important;
}
/* Focus ring */
div[data-baseweb="select"] > div:focus-within {
    border-color: #E23744 !important;
    box-shadow: 0 0 0 3px rgba(226,55,68,0.12) !important;
}
/* Multi-select tag chips */
span[data-baseweb="tag"] {
    background-color: #FDECEA !important;
    color: #E23744 !important;
    border-radius: 20px !important;
}

/* ── Extra fixes for Streamlit's own selectbox widgets ── */

/* location/price dropdown text and menu items */
div[data-testid="stSelectbox"] > div > div {
    color: #1C1C1C !important;
    background-color: #FFFFFF !important;
}

div[data-testid="stSelectbox"] [role="listbox"] {
    z-index: 9999 !important;
}

div[data-testid="stSelectbox"] [role="listbox"] li {
    color: #1C1C1C !important;
    background-color: #FFFFFF !important;
}

/* ensure multi-select dropdowns obey same rules */
div[data-testid="stMultiSelect"] > div > div {
    color: #1C1C1C !important;
    background-color: #FFFFFF !important;
}


/* ── Slider ── */
/* track and handle */
div[data-testid="stSlider"] div[role="slider"] { background: #E23744 !important; }
div[data-testid="stSlider"] > div > div > div:first-child { background: #E23744 !important; }

/* hide the floating tooltip value (the red text) since we display the selected value next to the slider */
div[data-testid="stThumbValue"],
/* legacy/new tick-bar ids used by different Streamlit versions */
div[data-testid="stTickBarMin"],
div[data-testid="stTickBarMax"],
div[data-testid="stTickBar"],
/* rc-slider / baseweb mark/text classes that Streamlit may emit */
div[data-testid="stSlider"] .rc-slider-mark,
div[data-testid="stSlider"] .rc-slider-mark-text,
div[data-testid="stSlider"] .rc-slider-dot,
div[data-testid="stSlider"] .rc-slider-step,
div[data-testid="stSlider"] .stSliderMark,
div[data-testid="stSlider"] [data-testid*="Tick"],
/* any span inside the slider (covers some Streamlit versions) */
div[data-testid="stSlider"] span {
    display: none !important;
}

/* defensive: make slider container positionable and place a small overlay on the left
   so any variant we missed is visually covered by the app background */
div[data-testid="stSlider"] { position: relative !important; }
div[data-testid="stSlider"]::before {
    content: "";
    position: absolute;
    left: 0;
    top: 32px;         /* tuned to sit where the little box appears */
    width: 42px;       /* covers the small red box width */
    height: 36px;      /* covers height of the small box */
    background: #F8F8F8; /* same as page bg so it blends */
    border-radius: 4px;
    pointer-events: none;
    z-index: 5;
}

/* ── Text input ── */
div[data-testid="stTextInput"] input {
    background: #FFFFFF !important;
    color: #1C1C1C !important;
    border-color: #DEDEDE !important;
    border-radius: 8px !important;
}
div[data-testid="stTextInput"] input::placeholder { color: #AAAAAA !important; }
div[data-testid="stTextInput"] input:focus {
    border-color: #E23744 !important;
    box-shadow: 0 0 0 3px rgba(226,55,68,0.12) !important;
}

/* ── Number input ── */
div[data-testid="stNumberInput"] input {
    background: #FFFFFF !important;
    color: #1C1C1C !important;
    border-color: #DEDEDE !important;
    border-radius: 8px !important;
}

/* ── Widget labels ── */
label[data-testid="stWidgetLabel"] p,
.stSelectbox label, .stMultiSelect label,
.stSlider label, .stNumberInput label, .stTextInput label {
    font-size: 0.75rem !important;
    font-weight: 700 !important;
    color: #555555 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.7px !important;
    font-family: 'Poppins', sans-serif !important;
}

/* ── Search button (and all st.button calls) ── */
div[data-testid="stButton"] > button {
    background: linear-gradient(135deg, #E23744 0%, #C0392B 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    font-size: 0.92rem !important;
    padding: 0.6rem 1.4rem !important;
    width: 100% !important;
    letter-spacing: 0.3px !important;
    font-family: 'Poppins', sans-serif !important;
    transition: all 0.2s ease !important;
}
div[data-testid="stButton"] > button:hover {
    box-shadow: 0 6px 18px rgba(226,55,68,0.38) !important;
    transform: translateY(-1px) !important;
    filter: brightness(1.06) !important;
}
div[data-testid="stButton"] > button:active { transform: translateY(0) !important; }

/* ── Hero Banner ── */
.hero-banner {
    background: linear-gradient(135deg, #E23744 0%, #b5213d 55%, #8a1530 100%);
    border-radius: 0 0 28px 28px;
    padding: 52px 48px 42px;
    margin: -1rem -2rem 2rem;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: "";
    position: absolute;
    inset: 0;
    background: url("data:image/svg+xml,%3Csvg width='60' height='60' viewBox='0 0 60 60' xmlns='http://www.w3.org/2000/svg'%3E%3Cg fill='none' fill-rule='evenodd'%3E%3Cg fill='%23ffffff' fill-opacity='0.05'%3E%3Cpath d='M36 34v-4h-2v4h-4v2h4v4h2v-4h4v-2h-4zm0-30V0h-2v4h-4v2h4v4h2V6h4V4h-4zM6 34v-4H4v4H0v2h4v4h2v-4h4v-2H6zM6 4V0H4v4H0v2h4v4h2V6h4V4H6z'/%3E%3C/g%3E%3C/g%3E%3C/svg%3E");
    pointer-events: none;
}
.hero-badge {
    display: inline-block;
    background: rgba(255,255,255,0.18);
    border: 1px solid rgba(255,255,255,0.3);
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 0.74rem;
    color: #FFFFFF;
    font-weight: 600;
    letter-spacing: 0.6px;
    margin-bottom: 14px;
}
.hero-title {
    font-family: 'Nunito', sans-serif !important;
    font-size: 2.5rem !important;
    font-weight: 900 !important;
    color: #FFFFFF !important;
    margin: 0 0 8px !important;
    line-height: 1.15 !important;
}
.hero-subtitle {
    font-size: 1rem !important;
    color: rgba(255,255,255,0.82) !important;
    margin: 0 !important;
    font-weight: 400 !important;
}

/* ── Filter section label ── */
.filter-section-label {
    font-size: 0.68rem;
    font-weight: 700;
    color: #888888;
    text-transform: uppercase;
    letter-spacing: 1.3px;
    margin: 0 0 8px 2px;
}

/* ── Divider ── */
.zomato-divider {
    height: 1px;
    background: linear-gradient(90deg, transparent, #DCDCDC, transparent);
    margin: 8px 0 22px;
}

/* ── Result header ── */
.result-header {
    display: flex;
    align-items: center;
    gap: 12px;
    margin: 8px 0 20px;
}
.result-label {
    font-family: 'Nunito', sans-serif;
    font-size: 1.45rem;
    font-weight: 800;
    color: #1C1C1C;
}
.result-count-badge {
    background: #FDECEA;
    color: #E23744;
    font-family: 'Nunito', sans-serif;
    font-size: 0.86rem;
    font-weight: 800;
    border-radius: 20px;
    padding: 3px 14px;
    border: 1px solid rgba(226,55,68,0.2);
}

/* ── Restaurant Card ── */
.restaurant-card {
    background: #FFFFFF;
    border-radius: 16px;
    box-shadow: 0 2px 14px rgba(0,0,0,0.07);
    border: 1px solid #EBEBEB;
    overflow: hidden;
    transition: all 0.22s ease;
    display: flex;
    flex-direction: column;
    height: 100%;
}
.restaurant-card:hover {
    box-shadow: 0 10px 30px rgba(226,55,68,0.16);
    transform: translateY(-4px);
    border-color: rgba(226,55,68,0.22);
}
.card-image-placeholder {
    width: 100%;
    height: 145px;
    background: linear-gradient(135deg, #fdecea 0%, #fbd4d8 50%, #f5b7bc 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 3rem;
    position: relative;
}
.card-image-placeholder::after {
    content: "";
    position: absolute;
    inset: 0;
    background: linear-gradient(to bottom, transparent 55%, rgba(0,0,0,0.04));
}
.card-rating-badge {
    position: absolute;
    top: 10px;
    right: 10px;
    background: #FFFFFF;
    border-radius: 20px;
    padding: 3px 10px;
    font-size: 0.80rem;
    font-weight: 800;
    box-shadow: 0 2px 8px rgba(0,0,0,0.13);
    display: flex;
    align-items: center;
    gap: 3px;
    font-family: 'Nunito', sans-serif;
    z-index: 2;
}
.card-rating-star { color: #F5A623; }
.card-body {
    padding: 14px 16px 16px;
    flex: 1;
    display: flex;
    flex-direction: column;
    background: #FFFFFF;
}
.card-name {
    font-family: 'Nunito', sans-serif;
    font-size: 1.05rem;
    font-weight: 800;
    color: #1C1C1C;
    margin-bottom: 4px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.card-location {
    font-size: 0.78rem;
    color: #777777;
    margin-bottom: 10px;
}
.card-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    margin-bottom: 12px;
    flex: 1;
    align-content: flex-start;
}
.cuisine-tag {
    background: #F5F5F5;
    border: 1px solid #E8E8E8;
    border-radius: 20px;
    padding: 2px 10px;
    font-size: 0.70rem;
    color: #555555;
    font-weight: 600;
    white-space: nowrap;
}
.card-footer {
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-top: 1px solid #F0F0F0;
    padding-top: 11px;
    margin-top: auto;
}
.card-price {
    font-size: 0.80rem;
    font-weight: 700;
    color: #1C1C1C;
}
.card-price-sub { font-size: 0.72rem; color: #888888; font-weight: 400; }

/* ── Detail panel ── */
.detail-panel {
    background: #FFFAF9;
    border: 1px solid #F0DEDE;
    border-radius: 12px;
    padding: 14px 18px;
    margin-top: 6px;
    font-size: 0.82rem;
    color: #444444;
    line-height: 1.7;
}
.detail-panel strong { color: #1C1C1C; }

/* ── Empty state ── */
.empty-state {
    text-align: center;
    padding: 64px 32px;
    background: #FFFFFF;
    border-radius: 16px;
    border: 2px dashed #E5E5E5;
    margin: 20px 0;
}
.empty-state-emoji { font-size: 3.2rem; margin-bottom: 14px; }
.empty-state-title {
    font-family: 'Nunito', sans-serif;
    font-size: 1.25rem;
    font-weight: 800;
    color: #1C1C1C;
    margin-bottom: 8px;
}
.empty-state-sub {
    font-size: 0.88rem;
    color: #777777;
    max-width: 340px;
    margin: 0 auto;
    line-height: 1.65;
}
</style>
"""

# ─── Helpers ───────────────────────────────────────────────────────────────────

PRICE_SYMBOL = {
    "low":     ("₹",    "Budget-friendly"),
    "medium":  ("₹₹",   "Mid-range"),
    "high":    ("₹₹₹",  "Fine dining"),
    "premium": ("₹₹₹₹", "Premium"),
}

CUISINE_EMOJI = {
    "indian": "🍛", "chinese": "🥢", "italian": "🍕", "mexican": "🌮",
    "japanese": "🍣", "thai": "🥡", "american": "🍔", "mediterranean": "🫒",
    "continental": "🍽️", "pizza": "🍕", "biryani": "🍚", "dessert": "🍰",
    "cafe": "☕", "bakery": "🥐", "seafood": "🦞", "fast food": "🍟",
    "burger": "🍔", "sandwich": "🥪", "noodle": "🍜", "sushi": "🍱",
    "beverage": "🥤", "ice cream": "🍦", "kebab": "🍢",
}


def _get_cuisine_emoji(cuisines_str: str) -> str:
    """Return an appropriate food emoji for the cuisine string."""
    if not cuisines_str:
        return "🍽️"
    lower = cuisines_str.lower()
    for key, emoji in CUISINE_EMOJI.items():
        if key in lower:
            return emoji
    return "🍽️"


def _resolve_col(row: pd.Series, *candidates: str, default: str = "") -> str:
    """Try multiple possible column names; return the first non-empty value.

    This is the key fix for Issue 2 — the dataset might use 'restaurant_name'
    instead of 'name', or 'city' instead of 'location', etc.
    """
    for c in candidates:
        val = row.get(c, None)
        if val is not None and str(val).strip() not in ("", "nan", "None"):
            return str(val).strip()
    return default


def render_restaurant_card(row: pd.Series) -> str:
    """Return the HTML string for one restaurant card."""
    name         = _resolve_col(row, "name", "restaurant_name", "res_name", "title", default="Restaurant")
    location     = _resolve_col(row, "location", "city", "area", "locality", "address")
    cuisines_raw = _resolve_col(row, "cuisines", "cuisine", "cuisine_type", "food_type")
    rating_raw   = _resolve_col(row, "rating", "aggregate_rating", "avg_rating", "user_rating")
    price_bucket = _resolve_col(row, "price_bucket", "price_range", "price_category")
    cost_raw     = _resolve_col(row, "average_cost_for_two", "cost_for_two", "avg_cost", "cost")

    # Rating colour-coding
    try:
        rating_val = float(rating_raw) if rating_raw else 0.0
    except (ValueError, TypeError):
        rating_val = 0.0
    rating_color   = "#27AE60" if rating_val >= 4.0 else "#F5A623" if rating_val >= 3.0 else "#E23744"
    rating_display = f"{rating_val:.1f}" if rating_val > 0 else "New"

    # Cuisine tags (max 3)
    cuisine_list = [c.strip() for c in cuisines_raw.split(",") if c.strip()][:3]
    tags_html = "".join(f'<span class="cuisine-tag">{c}</span>' for c in cuisine_list) \
                or '<span class="cuisine-tag">Multi-cuisine</span>'

    # Price
    price_sym, price_label = PRICE_SYMBOL.get(price_bucket.lower(), ("", ""))
    cost_str = ""
    if cost_raw:
        try:
            cost_str = f"₹{int(float(cost_raw))} for two"
        except Exception:
            cost_str = str(cost_raw)
    price_display = cost_str or price_label or "—"

    food_emoji   = _get_cuisine_emoji(cuisines_raw)
    display_name = name if len(name) <= 30 else name[:27] + "…"

    return f"""
<div class="restaurant-card">
    <div class="card-image-placeholder">
        {food_emoji}
        <div class="card-rating-badge" style="color:{rating_color};">
            <span class="card-rating-star">★</span>&nbsp;{rating_display}
        </div>
    </div>
    <div class="card-body">
        <div class="card-name" title="{name}">{display_name}</div>
        <div class="card-location">📍 {location or "—"}</div>
        <div class="card-tags">{tags_html}</div>
        <div class="card-footer">
            <span class="card-price">
                {price_sym}&nbsp;<span class="card-price-sub">{price_display}</span>
            </span>
        </div>
    </div>
</div>"""


def render_detail_panel(row: pd.Series) -> str:
    """Expanded detail panel shown below the card when View Details is clicked."""
    name         = _resolve_col(row, "name", "restaurant_name", "res_name", "title", default="Restaurant")
    location     = _resolve_col(row, "location", "city", "area", "locality", "address")
    cuisines_raw = _resolve_col(row, "cuisines", "cuisine", "cuisine_type", "food_type")
    rating_raw   = _resolve_col(row, "rating", "aggregate_rating", "avg_rating", "user_rating")
    cost_raw     = _resolve_col(row, "average_cost_for_two", "cost_for_two", "avg_cost", "cost")
    price_bucket = _resolve_col(row, "price_bucket", "price_range", "price_category")
    votes        = _resolve_col(row, "votes", "rating_count", "review_count", "num_reviews")
    highlights   = _resolve_col(row, "highlights", "tags", "features", "restaurant_type")
    url          = _resolve_col(row, "url", "menu_url", "website", "zomato_url")

    try:
        rating_val = float(rating_raw) if rating_raw else 0.0
    except Exception:
        rating_val = 0.0

    try:
        cost_disp = f"₹{int(float(cost_raw))} for two" if cost_raw else ""
    except Exception:
        cost_disp = str(cost_raw) if cost_raw else ""

    price_sym, price_label = PRICE_SYMBOL.get(price_bucket.lower(), ("", ""))

    rows_html = ""
    if location:
        rows_html += f"<div>📍 <strong>Location:</strong> {location}</div>"
    if cuisines_raw:
        rows_html += f"<div>🍽️ <strong>Cuisines:</strong> {cuisines_raw}</div>"
    if rating_val > 0:
        vote_str = f" ({votes} votes)" if votes else ""
        rows_html += f"<div>⭐ <strong>Rating:</strong> {rating_val:.1f} / 5.0{vote_str}</div>"
    if cost_disp:
        price_extra = f" · {price_sym} {price_label}" if price_sym else ""
        rows_html += f"<div>💰 <strong>Avg Cost:</strong> {cost_disp}{price_extra}</div>"
    if highlights:
        rows_html += f"<div>✨ <strong>Highlights:</strong> {highlights}</div>"
    if url:
        rows_html += f"<div>🔗 <a href='{url}' target='_blank' style='color:#E23744;'>View on Zomato</a></div>"
    if not rows_html:
        rows_html = "<div>No additional details available.</div>"

    return f"""
<div class="detail-panel">
    <div style="font-family:'Nunito',sans-serif;font-weight:800;font-size:1rem;color:#1C1C1C;margin-bottom:8px;">{name}</div>
    {rows_html}
</div>"""


# ─── Data loaders ──────────────────────────────────────────────────────────────

@st.cache_data
def load_cleaned_data() -> pd.DataFrame:
    path = Path(DEFAULT_DATA_DIR) / DEFAULT_CLEANED_FILENAME
    if not path.exists():
        st.error(f"Cleaned dataset not found at {path}. Please run the Phase 1 pipeline first.")
        return pd.DataFrame()
    return pd.read_parquet(path)


def _extract_cuisines(df: pd.DataFrame) -> List[str]:
    col = next((c for c in ("cuisines", "cuisine", "cuisine_type") if c in df.columns), None)
    if col is None:
        return []
    raw = df[col].dropna().astype(str)
    cats: set[str] = set()
    for entry in raw:
        for part in entry.split(","):
            v = part.strip()
            if v and v.lower() != "nan":
                cats.add(v)
    return sorted(cats)


def _extract_locations(df: pd.DataFrame) -> List[str]:
    col = next((c for c in ("location", "city", "area", "locality") if c in df.columns), None)
    if col is None:
        return []
    return sorted(v for v in df[col].dropna().astype(str).unique()
                  if v and v.lower() != "nan")


# ─── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    st.set_page_config(
        page_title="Zomato – AI Restaurant Recommendations",
        page_icon="🍽️",
        layout="wide",
    )

    # Inject all CSS
    st.markdown(ZOMATO_CSS, unsafe_allow_html=True)

    # ── Hero Banner ──
    st.markdown("""
<div class="hero-banner">
    <div class="hero-badge">✦ AI-Powered</div>
    <h1 class="hero-title">Discover your next<br>favourite restaurant 🍽️</h1>
    <p class="hero-subtitle">Personalised picks crafted by AI — just for your taste and mood.</p>
</div>""", unsafe_allow_html=True)

    # Load dataset
    df = load_cleaned_data()
    if df.empty:
        return

    locations       = ["Any"] + _extract_locations(df)
    cuisine_options = _extract_cuisines(df)
    price_buckets   = ["Any", "low", "medium", "high", "premium"]

    # ── Filter bar  ──
    # FIX 3: Never split an HTML div across separate st.markdown() calls.
    # Streamlit sanitises each call independently, so unclosed divs are stripped.
    # Use a plain label instead and let Streamlit columns handle layout.
    st.markdown('<p class="filter-section-label">🔍 &nbsp;Refine your search</p>', unsafe_allow_html=True)

    # Row 1 — Location · Cuisines · Price Range · Min Rating
    # give location and cuisines more room, price slightly wider
    # more space for the sliders/text so rating display fits
    col1, col2, col3, col4 = st.columns([2.4, 3.0, 1.8, 1.8])
    with col1:
        place = st.selectbox("📍 Location", locations, index=0)
    with col2:
        cuisines = st.multiselect("🍜 Cuisines", options=cuisine_options, placeholder="Any cuisine")
    with col3:
        price_bucket = st.selectbox("💰 Price Range", price_buckets, index=0)
    with col4:
        # floating slider 0–5 in half‑point steps, default 3.0. show label next to it.
        inner, label = st.columns([4,1])
        min_rating = inner.slider(
            "⭐ Min Rating",
            min_value=0.0,
            max_value=5.0,
            value=3.0,
            step=0.5,
            format="%g",
        )
        label.markdown(f"** {min_rating}+**")

    # Row 2 — Vibe/Occasion · Result count · Search
    col5, col6, col7 = st.columns([2.8, 0.9, 1.1])
    with col5:
        vibe_text = st.text_input(
            "✨ Vibe / Occasion",
            placeholder="e.g. romantic dinner, quick lunch, birthday party…",
        )
    with col6:
        top_k = st.number_input("# Results", min_value=1, max_value=5, value=5, step=1)
    with col7:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        submit = st.button("🔍 Search", use_container_width=True)

    st.markdown('<div class="zomato-divider"></div>', unsafe_allow_html=True)

    # ── Results ──────────────────────────────────────────────────────────────
    if submit:
        prefs = UserPreferences(
            place=None if place == "Any" else place,
            min_rating=min_rating,
            cuisines=cuisines,
            price_buckets=[] if price_bucket == "Any" else [price_bucket],
            vibe_text=None if not vibe_text else vibe_text,
        )

        with st.spinner("Finding the best restaurants for you…"):
            algo_recs = get_recommendations(prefs, top_k=max(top_k * 3, top_k), df=df)

            from phase3.client import GeminiClient
            try:
                llm_client = GeminiClient()
            except RuntimeError as e:
                st.warning(str(e))
                llm_client = None

            if llm_client is not None:
                try:
                    llm_recs = generate_llm_recommendations(
                        prefs, algo_recs, top_k=top_k, llm_client=llm_client
                    )
                except Exception as e:
                    # Catch API errors (bad key, quota, etc) so we don't crash
                    st.warning(f"Could not load AI reasoning: {e}")
                    llm_recs = pd.DataFrame()
            else:
                llm_recs = pd.DataFrame()

        if not llm_recs.empty:
            results = llm_recs
        else:
            # Fallback to algo_recs, but ensure we only show top_k (since we fetched top_k * 3)
            results = algo_recs.head(top_k) if not algo_recs.empty else algo_recs

        if results.empty:
            st.markdown("""
<div class="empty-state">
    <div class="empty-state-emoji">🍽️</div>
    <div class="empty-state-title">No restaurants found</div>
    <div class="empty-state-sub">
        We couldn't find anything matching your preferences.<br>
        Try broadening the location, cuisine, or lowering the minimum rating.
    </div>
</div>""", unsafe_allow_html=True)

        else:
            count = len(results)
            st.markdown(f"""
<div class="result-header">
    <span class="result-label">Top Picks</span>
    <span class="result-count-badge">{count} restaurant{"s" if count != 1 else ""}</span>
</div>""", unsafe_allow_html=True)

            # Initialise session-state set for expanded "More" cards
            # FIX 3: More/Less uses real Streamlit buttons + session_state
            if "expanded_cards" not in st.session_state:
                st.session_state.expanded_cards = set()

            # 3-column card grid
            chunks = [results.iloc[i:i+3] for i in range(0, len(results), 3)]
            for chunk in chunks:
                cols = st.columns(3, gap="medium")
                for col, (idx, restaurant) in zip(cols, chunk.iterrows()):
                    with col:
                        # Card HTML (name/location/cuisines/rating rendered here)
                        st.markdown(render_restaurant_card(restaurant), unsafe_allow_html=True)

                        # Toggle button — a real Streamlit button so it actually works
                        card_key = f"detail_{idx}"
                        is_open  = card_key in st.session_state.expanded_cards
                        btn_label = "▲ Less" if is_open else "▼ More"

                        if st.button(btn_label, key=card_key, use_container_width=True):
                            if is_open:
                                st.session_state.expanded_cards.discard(card_key)
                            else:
                                st.session_state.expanded_cards.add(card_key)
                            st.rerun()

                        # LLM reasoning panel rendered beneath when expanded
                        if card_key in st.session_state.expanded_cards:
                            print(f"[DEBUG] Expanded card {idx}. Columns: {list(restaurant.keys().astype(str))}")
                            llm_reason = _resolve_col(restaurant, "llm_reason")
                            llm_best_for = _resolve_col(restaurant, "llm_best_for")
                            if llm_reason:
                                reason_html = f"""
<div class="detail-panel">
    <div style="font-family:'Nunito',sans-serif;font-weight:800;font-size:0.92rem;color:#E23744;margin-bottom:6px;">🤖 Why we recommend this</div>
    <div style="color:#444;line-height:1.7;">{llm_reason}</div>
    {f'<div style="margin-top:8px;color:#777;font-size:0.82rem;"><strong>Best for:</strong> {llm_best_for}</div>' if llm_best_for else ''}
</div>"""
                                st.markdown(reason_html, unsafe_allow_html=True)
                            else:
                                st.markdown(render_detail_panel(restaurant), unsafe_allow_html=True)

    else:
        # Welcome / idle state
        st.markdown("""
<div class="empty-state">
    <div class="empty-state-emoji">✨</div>
    <div class="empty-state-title">Ready to find your next meal?</div>
    <div class="empty-state-sub">
        Set your preferences above and hit <strong>Search</strong> — our AI will curate
        the perfect restaurant list just for you.
    </div>
</div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()