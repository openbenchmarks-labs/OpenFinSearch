"""Linkup search and page fetch."""

from __future__ import annotations

from ..search_api import Adapter, HttpRequest, dedupe, env, hit, json_headers


class Linkup(Adapter):
    env_keys = ("LINKUP_API_KEY",)
    native_fetch = True

    def __init__(self, depth: str = "standard"):
        self.depth = depth

    def search_request(self, query, max_results):
        return HttpRequest("POST", "https://api.linkup.so/v1/search",
                           json_headers(Authorization=f"Bearer {env('LINKUP_API_KEY')}"),
                           {"q": query, "depth": self.depth, "outputType": "searchResults", "includeImages": False},
                           timeout=120 if self.depth == "deep" else 60)

    def parse_hits(self, payload, max_results):
        return dedupe([hit(i.get("url"), i.get("name"), i.get("content"))
                       for i in payload.get("results") or []], max_results)

    def fetch_request(self, url, objective, max_chars):
        return HttpRequest("POST", "https://api.linkup.so/v1/fetch",
                           json_headers(Authorization=f"Bearer {env('LINKUP_API_KEY')}"),
                           {"url": url, "renderJs": False})

    def parse_page(self, payload, url):
        data = payload or {}
        return data.get("markdown") or "", data.get("url") or url, ""
