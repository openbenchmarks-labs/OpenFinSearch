"""срезAI (srezai) search and page read.

срезAI is a Russian web-access API for AI agents: live web search, page reading
as clean Markdown, PDF/document parsing and structured extraction. The public
endpoint used here is https://srezai.ru/api/v1 — search returns snippets plus a
publication date where the engine exposes one, and read returns Markdown.
"""

from __future__ import annotations

from typing import Any

from ..search_api import Adapter, HttpRequest, dedupe, env, hit, json_headers


class Srezai(Adapter):
    env_keys = ("SREZAI_API_KEY",)
    native_fetch = True

    def __init__(self, extra: dict[str, Any] | None = None):
        self.extra = extra or {}

    def search_request(self, query: str, max_results: int) -> HttpRequest:
        return HttpRequest(
            "POST",
            "https://srezai.ru/api/v1/search",
            json_headers(Authorization=f"Bearer {env('SREZAI_API_KEY')}"),
            {"query": query, "num": max_results, **self.extra},
        )

    def parse_hits(self, payload: dict[str, Any], max_results: int) -> list[dict[str, Any]]:
        return dedupe(
            [
                hit(
                    item.get("url"),
                    item.get("title"),
                    item.get("content") or item.get("snippet") or item.get("excerpt"),
                    {"score": item.get("score"), "engine": item.get("engine")},
                )
                for item in payload.get("results") or []
            ],
            max_results,
        )

    def fetch_request(self, url: str, objective: str, max_chars: int) -> HttpRequest:
        return HttpRequest(
            "POST",
            "https://srezai.ru/api/v1/read",
            json_headers(Authorization=f"Bearer {env('SREZAI_API_KEY')}"),
            {"url": url, "maxChars": max_chars},
        )

    def parse_page(self, payload: Any, url: str) -> tuple[str, str, str]:
        page = payload if isinstance(payload, dict) else {}
        return page.get("markdown") or "", page.get("url") or url, page.get("title") or ""
