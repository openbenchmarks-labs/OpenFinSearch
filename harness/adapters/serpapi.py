"""SerpApi Search Index and Google Light. Search only: no page fetch."""

from __future__ import annotations

from ..search_api import Adapter, HttpRequest, dedupe, env, hit


class SerpApi(Adapter):
    env_keys = ("SERPAPI_API_KEY",)

    def __init__(self, engine: str):
        self.engine = engine

    def search_request(self, query, max_results):
        params = {"engine": self.engine, "q": query, "api_key": env("SERPAPI_API_KEY")}
        if self.engine == "search_index":
            params["num"] = max(1, min(max_results, 100))
        return HttpRequest("GET", "https://serpapi.com/search.json", {"Accept": "application/json"},
                           params=params, timeout=45)

    def _parse_search(self, payload, max_results, live):
        status = (payload.get("search_metadata") or {}).get("status")
        state = str((payload.get("search_information") or {}).get("organic_results_state") or "").lower()
        error = str(payload.get("error") or "")
        if status == "Success" and ("hasn't returned any results" in error.lower() or state == "fully empty"):
            return [], None
        if error or status == "Error":
            return [], error or "SerpApi search failed"
        return super()._parse_search(payload, max_results, live)

    def parse_hits(self, payload, max_results):
        return dedupe([hit(i.get("link"), i.get("title"), i.get("snippet"))
                       for i in payload.get("organic_results") or [] if isinstance(i, dict)], max_results)
