"""Direct Tavily web-search auxiliary."""

from __future__ import annotations

import re
from datetime import datetime, timezone

import requests

from ...contracts import ToolResult
from .settings import WebSearchSettings


class WebSearch:
    endpoint = "https://api.tavily.com/search"
    content_limit = 600
    total_text_limit = 2500
    excluded_line_pattern = re.compile(
        r"(?:mailto:|tel:|phone|telephone|e-mail|email|marketing|newsletter|"
        r"hazard|safety statement|risk statement|toxic|nerve agent|weapon)",
        flags=re.I,
    )
    generic_query_terms = {
        "supplier", "product", "purity", "package", "pack", "size",
        "cas", "doi", "page", "official", "source", "research",
        "study", "paper", "截至", "核查", "公开", "供应", "页面",
        "纯度", "包装", "规格", "产品", "优先", "检索",
    }

    @classmethod
    def _query_identifiers(cls, query: str) -> set[str]:
        identifiers = set(
            value.lower()
            for value in re.findall(
                r"10\.\d{4,9}/[-._;()/:A-Z0-9]+|\b\d{2,7}-\d{2}-\d\b",
                query,
                flags=re.I,
            )
        )
        for quoted in re.findall(r'["“”]([^"“”]{5,120})["“”]', query):
            identifiers.add(quoted.lower().strip())
        tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9'()\-]{5,}", query)
        identifiers.update(
            token.lower()
            for token in tokens
            if token.lower() not in cls.generic_query_terms
        )
        return identifiers

    @classmethod
    def _matches_query(cls, item: dict, query: str) -> bool:
        identifiers = cls._query_identifiers(query)
        if not identifiers:
            return True
        searchable = " ".join(
            str(item.get(key) or "")
            for key in ("title", "url", "content", "raw_content")
        ).lower()
        return any(identifier in searchable for identifier in identifiers)

    def __init__(self, settings: WebSearchSettings | None = None, *, session=None):
        self.settings = settings or WebSearchSettings.from_env()
        self.session = session or requests.Session()
        self.call_count = 0

    def __call__(self, query: str) -> ToolResult:
        capability = "search"
        if not self.settings.api_key:
            return ToolResult(
                entity="web_search",
                capability=capability,
                status="unavailable",
                evidence_type="retrieved_claim",
                message="TAVILY_API_KEY is required for live web search.",
            )
        if self.call_count >= self.settings.max_calls:
            return ToolResult(
                entity="web_search",
                capability=capability,
                status="unavailable",
                evidence_type="retrieved_claim",
                message=(
                    f"The per-task web-search budget of {self.settings.max_calls} "
                    "calls is exhausted. Preserve remaining source claims as "
                    "unconfirmed instead of repeating overlapping searches."
                ),
                metadata={"query": query, "call_count": self.call_count},
            )
        self.call_count += 1
        try:
            response = self.session.post(
                self.endpoint,
                json={
                    "api_key": self.settings.api_key,
                    "query": query,
                    "search_depth": "advanced",
                    "max_results": self.settings.max_results,
                    "include_answer": False,
                    "include_raw_content": False,
                },
                timeout=self.settings.timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError, OSError) as exc:
            return ToolResult(
                entity="web_search",
                capability=capability,
                status="unavailable",
                evidence_type="retrieved_claim",
                message=str(exc),
            )
        retrieved_at = datetime.now(timezone.utc).isoformat()
        records = []
        remaining_text = self.total_text_limit
        for item in payload.get("results", []):
            if not item.get("url"):
                continue
            if not self._matches_query(item, query):
                continue
            summary = (item.get("content") or "")[: min(
                self.content_limit, remaining_text
            )] or None
            remaining_text -= len(summary or "")
            records.append(
                {
                    "title": item.get("title"),
                    "url": item.get("url"),
                    "content": summary,
                    "score": item.get("score"),
                    "retrieved_at": retrieved_at,
                }
            )
        return ToolResult(
            entity="web_search",
            capability=capability,
            status="complete" if records else "partial",
            evidence_type="retrieved_claim",
            records=records,
            message=None if records else "Tavily returned no results.",
            metadata={
                "query": query,
                "result_count": len(records),
                "call_count": self.call_count,
                "max_calls": self.settings.max_calls,
            },
        )
