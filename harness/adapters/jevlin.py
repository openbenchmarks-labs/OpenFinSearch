"""Jevlin search: one call asks several search indexes and returns one merged list. Fast tier only: the `economy`
and `standard` presets."""

from __future__ import annotations

import os
import re

from ..search_api import Adapter, HttpRequest, dedupe, env, hit, json_headers
from .parallel import site_filters


class Jevlin(Adapter):
    """Jevlin's fast tier under a named preset (`fast_set`). The agent gets the merged view: one entry per page
    across the preset's indexes, with that page's excerpt. `cache: refresh` makes every call a live fan-out, so
    no answer, latency or cost comes from Jevlin's response cache. The board prices a search at the preset's list
    price (tools/jevlin.yaml). No page fetch here. JEVLIN_BASE_URL names another deployment than the hosted
    service (its key must come from that deployment)."""
    env_keys = ("JEVLIN_API_KEY",)
    objective_search = True   # Jevlin takes an `objective` beside the keyword query and hands it to its indexes

    def __init__(self, fast_set: str):
        self.fast_set = fast_set

    def search_request(self, query, max_results, objective=None):
        n = max(1, min(max_results, 25))
        search_query, hosts = site_filters(query, paths=False)   # domain_filter takes bare hostnames, at most 16
        base = os.environ.get("JEVLIN_BASE_URL", "").strip().rstrip("/") or "https://api.jevlin.ai"
        body = {"query": search_query or " ".join(hosts) or query, "tier": "fast", "fast_set": self.fast_set,
                "view": "merged", "max_results": n, "merged_limit": n, "page_chars": 4000, "cache": "refresh"}
        if (objective or "").strip():
            body["objective"] = objective.strip()
        if hosts:
            body["domain_filter"] = hosts[:16]
        return HttpRequest("POST", f"{base}/v1/search",
                           json_headers(Authorization=f"Bearer {env('JEVLIN_API_KEY')}"),
                           body, timeout=60)

    def parse_hits(self, payload, max_results):
        hits = []
        for page in payload.get("merged") or []:
            if not isinstance(page, dict):
                continue
            found_by = [f.get("provider") for f in page.get("found_by") or [] if isinstance(f, dict)]
            h = hit(page.get("url"), page.get("title"), page.get("excerpt"), {"found_by": found_by})
            day = re.match(r"\d{4}-\d{2}-\d{2}", str(page.get("published") or ""))
            if day:
                h["published"] = day.group(0)
            hits.append(h)
        return dedupe(hits, max_results)
