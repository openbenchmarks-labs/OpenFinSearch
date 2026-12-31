"""Valyu Search, web results only. https://docs.valyu.ai/api-reference/endpoint/search"""

from ..search_api import Adapter, HttpRequest, _day, dedupe, env, hit, json_headers


class Valyu(Adapter):
    env_keys = ("VALYU_API_KEY",)

    def __init__(self, result_usd: float):
        self.result_usd = result_usd

    def search_request(self, query, max_results):
        return HttpRequest("POST", "https://api.valyu.ai/v1/search",
                           json_headers(**{"X-API-Key": env("VALYU_API_KEY")}),
                           {"query": query, "search_type": "web", "max_num_results": max_results})

    def parse_hits(self, payload, max_results):
        hits = []
        for row in _results(payload):
            if not isinstance(row, dict) or not isinstance(row.get("url"), str):
                continue
            entry = hit(row["url"], row.get("title"), row.get("content") or row.get("description"),
                        {"source": row.get("source"), "publication_date": row.get("publication_date")})
            hits.append(entry)
        return dedupe(hits, max_results)

    def search_cost(self, payload):
        # Bill all verified web results before filtering and deduplication.
        counts = payload.get("results_by_source", {}) if isinstance(payload, dict) else {}
        if not isinstance(counts, dict):
            return None
        for source, count in counts.items():
            if type(count) is not int or count < 0 or (source != "web" and count != 0):
                return None

        rows = _results(payload)
        web = counts.get("web", 0)
        if web != len(rows):
            return None
        for row in rows:
            if isinstance(row, dict) and row.get("source") not in (None, "web"):
                return None
        return web * self.result_usd

    def search(self, query, *, max_results=10, live=False, objective=None):
        call = super().search(query, max_results=max_results, live=live, objective=objective)
        if call.status != "ok":
            return call

        data = call.raw_response
        if (not isinstance(data, dict) or data.get("success") is not True
                or not isinstance(data.get("results"), list)):
            call.error = "Valyu returned an unsuccessful or malformed search response"
        elif call.cost_usd is None:
            call.error = "Valyu returned inconsistent source counts or non-web results"
        elif data["results"] and not call.hits:
            call.status = "error"
            call.error = "Valyu returned no usable URLs in a nonempty result set"
            return call

        if call.error:
            call.status = "error"
            call.hits, call.cost_usd = [], 0.0
            return call

        # Filter unusable rows without modifying the raw response or billed count.
        data = {
            **data,
            "results": [
                row for row in data["results"]
                if isinstance(row, dict)
                and isinstance(row.get("url"), str)
                and row["url"].strip()
            ],
        }

        # A later duplicate may supply the only publication date. Prefer it to generic timestamps.
        dates = {}
        for row in data["results"]:
            if day := _day(row.get("publication_date")):
                dates.setdefault(row["url"].strip(), day)
        for entry in call.hits:
            day = dates.get(entry["url"].strip())
            if day:
                entry["published"] = day
        return call


def _results(payload):
    rows = payload.get("results") if isinstance(payload, dict) else None
    return rows if isinstance(rows, list) else []

