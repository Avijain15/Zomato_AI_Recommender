from __future__ import annotations

from abc import ABC, abstractmethod

import requests

from .config import GrokConfig


class LLMClient(ABC):
    """
    Minimal abstraction over an LLM text generation API.

    This interface is intentionally small so that it can easily be mocked in
    tests (avoiding real network calls to Grok).
    """

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """
        Generate a text completion given system and user prompts.

        Implementations should return the raw text content produced by the LLM.
        """


class GrokClient(LLMClient):
    """
    Concrete LLM client that talks to the Grok API.

    NOTE: This client is not exercised in tests; tests should inject a fake
    implementation of `LLMClient` instead.
    """

    def __init__(self, config: GrokConfig | None = None) -> None:
        self._config = config or GrokConfig.from_env()

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        from .config import GROK_MODEL_NAMES
        
        payload = {
            "model": self._config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self._config.api_key}",
            "Content-Type": "application/json",
        }

        # Try the configured model first, then fallback to other known models if 400
        models_to_try = [self._config.model] + [m for m in GROK_MODEL_NAMES if m != self._config.model]
        last_error = None
        
        for model in models_to_try:
            payload["model"] = model
            try:
                response = requests.post(
                    self._config.base_url, json=payload, headers=headers, timeout=60
                )
                
                if response.status_code == 400 and "Model not found" in response.text:
                    # Try next model
                    last_error = response.text
                    print(f"[DEBUG] Model '{model}' not found, trying next...", flush=True)
                    continue
                
                # Log error details for other errors
                if response.status_code != 200:
                    print(f"[ERROR] API returned {response.status_code}: {response.text}", flush=True)
                
                response.raise_for_status()
                data = response.json()

                # The exact response shape may vary; we assume an OpenAI-style schema.
                try:
                    return data["choices"][0]["message"]["content"]
                except (KeyError, IndexError) as exc:
                    raise RuntimeError(
                        f"Unexpected Grok response format: {data!r}"
                    ) from exc
            except requests.exceptions.RequestException as e:
                last_error = str(e)
                continue
        
        # If all models failed, raise the last error
        raise RuntimeError(f"All Grok models failed. Last error: {last_error}")


class GeminiClient(LLMClient):
    """
    Concrete LLM client that talks to Google Gemini API via Google AI Studio.
    """

    def __init__(self, api_key: str | None = None) -> None:
        import os
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY environment variable is not set. "
                "Set it or pass it to GeminiClient(api_key='...')"
            )
        self.model = "gemini-2.5-flash"
        self.base_url = "https://generativelanguage.googleapis.com/v1/models"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Call Google Gemini API and return the generated text."""
        url = f"{self.base_url}/{self.model}:generateContent?key={self.api_key}"
        
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": f"{system_prompt}\n\n{user_prompt}"}
                    ]
                }
            ]
        }
        
        headers = {
            "Content-Type": "application/json",
        }
        
        response = requests.post(url, json=payload, headers=headers, timeout=60)
        
        # Log error details for debugging
        if response.status_code != 200:
            print(f"[ERROR] Gemini API returned {response.status_code}: {response.text}", flush=True)
        
        response.raise_for_status()
        data = response.json()

        # Gemini response format
        try:
            return data["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                f"Unexpected Gemini response format: {data!r}"
            ) from exc

