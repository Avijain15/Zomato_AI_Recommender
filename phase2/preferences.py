from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class UserPreferences:
    """
    Structured representation of a user's restaurant preferences.

    This object is intentionally simple so it can be constructed directly from
    API payloads or frontend forms in later phases.
    """

    place: Optional[str] = None
    min_rating: float = 0.0
    cuisines: List[str] = field(default_factory=list)
    price_buckets: List[str] = field(default_factory=list)
    vibe_text: Optional[str] = None

    def normalized_cuisines(self) -> List[str]:
        return [c.strip().lower() for c in self.cuisines if c.strip()]

    def normalized_price_buckets(self) -> List[str]:
        return [b.strip().lower() for b in self.price_buckets if b.strip()]

    def normalized_place(self) -> Optional[str]:
        return self.place.strip().lower() if self.place else None

