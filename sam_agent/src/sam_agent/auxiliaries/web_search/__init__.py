"""Tavily web-search auxiliary."""

from .settings import WebSearchSettings
from .tool import WebSearch

__all__ = ["WebSearch", "WebSearchSettings"]
