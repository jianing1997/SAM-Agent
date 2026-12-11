"""Configuration for direct Tavily search requests."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass(frozen=True)
class WebSearchSettings:
    api_key: str | None = field(default=None, repr=False)
    timeout: float = 20.0
    max_results: int = 10
    max_calls: int = 4

    @classmethod
    def from_env(cls) -> "WebSearchSettings":
        return cls(
            api_key=os.getenv("TAVILY_API_KEY"),
            timeout=float(os.getenv("SAM_TAVILY_HTTP_TIMEOUT", "20")),
            max_results=int(os.getenv("SAM_TAVILY_MAX_RESULTS", "10")),
            max_calls=int(os.getenv("SAM_TAVILY_MAX_CALLS", "4")),
        )
