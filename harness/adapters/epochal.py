"""Epochal Live Search and Live Fetch (docs.epochal.com/docs/search, /docs/fetch).

Live, not Time Portal: Time Portal answers from an archive frozen at an `Accept-Datetime` in the past, built for
backtests; this benchmark asks about facts as they stand now, and live lookup about today's close.

Search sends `query` and `num_results` only: `include_text` stays off, so the agent gets Epochal's snippets as it
does every other API's. `num_results` is capped at 10, the most one search is billed at the list price. A result
that is an Epochal World page carries a structured `entity` (a stock's latest session and intraday quote, a
company's profile); its properties are added to that hit's snippet as JSON, whole, so the figures reach the agent.
"""

from __future__ import annotations

import json
from typing import Any

from ..search_api import Adapter, HttpRequest, dedupe, env, hit, json_headers

MAX_RESULTS = 10   # $5 per 1,000 searches covers up to 10 results; each extra result costs more


class Epochal(Adapter):
    env_keys = ("EPOCHAL_API_KEY",)
    native_fetch = True

    def search_request(self, query, max_results):
        return HttpRequest("POST", "https://api.epochal.com/v1/search",
                           json_headers(**{"x-api-key": env("EPOCHAL_API_KEY")}),
                           {"query": query, "num_results": max(1, min(max_results, MAX_RESULTS))})

    def parse_hits(self, payload, max_results):
        rows = payload.get("results") if isinstance(payload, dict) else None
        return dedupe([hit(r.get("url"), r.get("title"), snippet(r),
                           {"published_at": r.get("published_at"), "domain": r.get("domain"),
                            **({"entity_id": r["entity"].get("id"), "entity_type": r["entity"].get("type")}
                               if isinstance(r.get("entity"), dict) else {})})
                       for r in (rows if isinstance(rows, list) else []) if isinstance(r, dict)], max_results)

    def fetch_request(self, url, objective, max_chars):
        return HttpRequest("POST", "https://api.epochal.com/v1/fetch",
                           json_headers(**{"x-api-key": env("EPOCHAL_API_KEY")}),
                           {"url": url, "max_characters": max(1, min(int(max_chars), 1_000_000))})

    def parse_page(self, payload, url):
        """A page Epochal could not read comes back 200 with `status: error` and empty content: a failed fetch."""
        item = payload if isinstance(payload, dict) else {}
        if item.get("status") != "success":
            return "", url, ""
        return item.get("content") or "", item.get("final_url") or url, item.get("title") or ""


def snippet(result: dict[str, Any]) -> str:
    """The result's snippet, then its World entity's properties when it has one."""
    text = str(result.get("snippet") or "").strip()
    entity = result.get("entity")
    if not isinstance(entity, dict):
        return text
    data = json.dumps(entity.get("properties"), ensure_ascii=False, separators=(",", ":"))
    label = f"Epochal World {entity.get('type') or 'entity'} data (updated {entity.get('updated_at') or 'unknown'}): "
    return "\n".join(p for p in (text, label + data) if p)
