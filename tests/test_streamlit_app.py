from __future__ import annotations

from pathlib import Path
import sys, os

# ensure the workspace root is on sys.path so `import streamlit_app` works
sys.path.append(os.getcwd())

import pandas as pd

import streamlit_app


def test_extract_helpers() -> None:
    df = pd.DataFrame(
        {
            "location": ["A", "B", "A"],
            "cuisines": ["x,y", "z", "y"],
        }
    )
    assert streamlit_app._extract_locations(df) == ["A", "B"]
    assert streamlit_app._extract_cuisines(df) == ["x", "y", "z"]


def test_load_cleaned_data(tmp_path, monkeypatch) -> None:
    # write a small parquet file into a temporary directory and override
    # the DEFAULT_DATA_DIR used by the app.
    monkeypatch.setattr(streamlit_app, "DEFAULT_DATA_DIR", tmp_path)
    fake_df = pd.DataFrame({"foo": [1, 2, 3]})
    fake_path = tmp_path / streamlit_app.DEFAULT_CLEANED_FILENAME
    fake_df.to_parquet(fake_path)

    loaded = streamlit_app.load_cleaned_data()
    pd.testing.assert_frame_equal(loaded, fake_df)


def test_gemini_client_requires_api_key(monkeypatch):
    # ensure no key in environment
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    from phase3.client import GeminiClient
    import pytest

    with pytest.raises(RuntimeError):
        GeminiClient()


def test_slider_configuration():
    import inspect
    source = inspect.getsource(streamlit_app)
    # check the slider call has expected parameters
    assert 'min_value=0.0' in source
    assert 'max_value=5.0' in source
    assert 'value=3.0' in source
    assert 'step=0.5' in source
    assert 'format="%g"' in source


def test_env_file_loading(monkeypatch, tmp_path):
    """Writing a phase3/.env file should populate the environment."""
    from pathlib import Path
    import os, sys, importlib

    # ensure no key already set so loader will read from file
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    env_dir = Path(__file__).parent.parent / "phase3"
    env_dir.mkdir(exist_ok=True)
    env_file = env_dir / ".env"
    env_file.write_text("GOOGLE_API_KEY=xyz123\n")

    # reload the module so the top-level loader runs again
    if "streamlit_app" in sys.modules:
        del sys.modules["streamlit_app"]
    import streamlit_app

    assert os.getenv("GOOGLE_API_KEY") == "xyz123"

    # cleanup
    env_file.unlink()
