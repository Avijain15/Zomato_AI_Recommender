from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


GROK_API_KEY_ENV_VAR = "GROK_API_KEY"

# These values are defined so the Grok client can be wired later.
GROK_API_BASE_URL = "https://api.x.ai/v1/chat/completions"
# Try these models in order; the API will use the first available one
GROK_MODEL_NAMES = ["grok-2", "grok-vision-beta", "grok-1", "grok-beta"]
GROK_MODEL_NAME = GROK_MODEL_NAMES[0]


@dataclass
class GrokConfig:
    """
    Configuration required to talk to the Grok API.

    In production, the API key should be supplied via the GROK_API_KEY
    environment variable.
    """

    api_key: str
    base_url: str = GROK_API_BASE_URL
    model: str = GROK_MODEL_NAME

    @classmethod
    def from_env(cls) -> "GrokConfig":
        api_key: Optional[str] = os.getenv(GROK_API_KEY_ENV_VAR)
        if not api_key:
            raise RuntimeError(
                f"{GROK_API_KEY_ENV_VAR} environment variable is not set. "
                "Set it before using the real Grok client."
            )
        return cls(api_key=api_key)

