
"""Linkup search at configurable depth, with standard or pro page fetch."""

from __future__ import annotations

from ..search_api import Adapter, HttpRequest, dedupe, env, hit, json_headers


class Linkup(Adapter):
    """Linkup search. Depth and fetch mode are configured per setup in tools/linkup.yaml."""

    env_keys = ("LINKUP_API_KEY",)
    native_fetch = True

    def __init__(self, depth: str, fetch_mode: str):
        self.depth, self.fetch_mode = depth, fetch_mode

    def search_request(self, query, max_results):
        return HttpRequest("POST", "https://api.linkup.so/v1/search",
                           json_headers(Authorization=f"Bearer {env('LINKUP_API_KEY')}"),
                           {"q": query, "depth": self.depth, "outputType": "searchResults",
                            "maxResults": max(1, min(max_results, 20))})

    def parse_hits(self, payload, max_results):
        rows = payload.get("results") if isinstance(payload, dict) else None
        hits = []
        for r in (rows if isinstance(rows, list) else []):
            if not isinstance(r, dict):
                continue
            item = hit(r.get("url"), r.get("name") or r.get("title"),
                       r.get("content") or r.get("snippet"), {"type": r.get("type")})
            if r.get("publishedAt"):
                item["published"] = str(r["publishedAt"])[:10]
            hits.append(item)
        return dedupe(hits, max_results)

    def fetch_request(self, url, objective, max_chars):
        return HttpRequest("POST", "https://api.linkup.so/v1/fetch",
                           json_headers(Authorization=f"Bearer {env('LINKUP_API_KEY')}"),
                           {"url": url, "extractImages": False, "includeRawContent": False,
                            "renderJs": False, "mode": self.fetch_mode})

    def parse_page(self, payload, url):
        item = payload if isinstance(payload, dict) else {}
        return item.get("markdown") or "", item.get("url") or url, item.get("title") or ""