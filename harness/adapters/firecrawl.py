"""Firecrawl search, scrape, and hosted MCP (Scout + Alexandria).

Search setup (`firecrawl`, agreed with Firecrawl on 11 Dec 2026, the same on historical, multi-hop and live lookup):
`/v2/search` with `query`, `limit` and `enrichment: true`; no `scrapeOptions`; `highlights` left at Firecrawl's
default (on). Enterprise and ZDR keys default enrichment to off, so the adapter sends it explicitly. The extra
results Firecrawl returns in `data.additionalResults` are handed to the agent ahead of the web results, as tako.py
does with its data cards, and are not deduplicated against them (Firecrawl review, 15 Dec 2026: a structured result
that shares a URL with a web hit carries different content).

MCP setup (`firecrawl_mcp`, Scout + Alexandria):
Runs the multi-turn agent loop (`harness/agent.py:_run_mcp`) over Firecrawl's hosted MCP server
(`https://mcp.firecrawl.dev/v2/mcp`) exposing `firecrawl_search`, `alexandria_library_search` (free catalogue
browsing), `alexandria_library_read` (typed Alexandria providers including SEC EDGAR, Yahoo Finance, Fiscal.ai,
StockAnalysis, and FRED), and `firecrawl_scrape` (in `search_fetch` mode only). Sessions and immutable tool specs
are cached thread-safely across concurrent workers, and any actual handshake latency is included honestly.
For single-query live closing-price lookups (`live=True`), `search()` calls MCP `firecrawl_search` and, when a
stock ticker is present in explicit ticker wordings or verified quote URLs matching the company name, also reads the
live structured quote from Alexandria (`finance-yahoo-com/equities/quote`) and places that card ahead of the web
results, priced at exact reported credits x `usd_per_credit` ($0.00083/credit).
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from ..firecrawl_mcp import FirecrawlMcp, McpConnectionError, extract_mcp_credits_detail
from ..search_api import Adapter, HttpRequest, VendorCall, dedupe, env, hit, json_headers, result_dates

ADDITIONAL_URL = "firecrawl://additional-result"   # stands in for an additional result that carries no URL
ALEXANDRIA_CARD_URL = "firecrawl://alexandria"
_ET = ZoneInfo("America/New_York")

# Explicit ticker symbols: US/intl equities such as AAPL, A, ON, BRK.B, BRK-B, MC.PA, 1211.HK, 7203.T.
_TICKER_RE = r"(?:[A-Z]{1,5}(?:[.-][A-Z]{1,4})?|\d{1,5}\.[A-Z]{1,4})"
_PAREN_TICKER = re.compile(rf"\(({_TICKER_RE})\)")
_WHAT_DID_TICKER = re.compile(rf"\b[Ww]hat did ({_TICKER_RE}) close\b")
# Strictly anchored to the explicit `{ticker}` wordings in harness/live_collect.py (`WORDINGS[0, 2, 5]`), never
# matching `{name}`-only wordings (`{name} share price close ...`, `{name} stock closing price ...`, `BYD Company ...`).
_EXPLICIT_SLOT_TICKER = re.compile(rf"^({_TICKER_RE})\s+(?:closing price|stock price at close|close)\b")
_US_SHARE_CLASS_DOT = re.compile(r"^([A-Z]{1,4})\.([A-Z])$")
_OPTION_SYMBOL = re.compile(r"\d{6}[CP]\d", re.IGNORECASE)
_YAHOO_QUOTE_URL = re.compile(
    r"https?://(?:[\w-]+\.)?finance\.yahoo\.com/quote/([A-Za-z0-9]{1,6}(?:[.-][A-Za-z]{1,4})?)(?:/|\?|$)"
)
_STOCKANALYSIS_URL = re.compile(
    r"https?://(?:www\.)?stockanalysis\.com/stocks/([A-Za-z0-9]{1,6}(?:[.-][A-Za-z]{1,4})?)(?:/|\?|$)"
)
# Exclude only unambiguous non-ticker tokens; real single/two-letter NYSE tickers such as "A" (Agilent) and
# "ON" (ON Semiconductor) are explicitly allowed on explicit ticker wordings.
_EXPLICIT_NON_TICKERS = frozenset({
    "AM", "PM", "ET", "EST", "EDT", "UTC", "USA", "USD", "EUR",
    "NYSE", "NASDAQ", "SEC", "ETF", "IPO", "THE", "WHAT", "STOCK", "SHARE", "PRICE", "CLOSE",
})
_QUERY_STOP_WORDS = frozenset({
    "what", "did", "close", "closed", "closing", "at", "on", "in", "of", "for", "the", "a", "an",
    "stock", "share", "shares", "price", "prices", "official", "today", "yesterday", "company",
    "corp", "corporation", "inc", "ltd", "limited", "plc", "group", "holdings", "holdings", "co",
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "oct", "nov", "dec",
})


class Firecrawl(Adapter):
    env_keys = ("FIRECRAWL_API_KEY",)
    native_fetch = True

    def __init__(
        self,
        enrichment: bool = False,
        mcp_search: bool = False,
        usd_per_credit: float = 0.00083,
        tools: list[str] | tuple[str, ...] | None = None,
    ):
        self.enrichment = enrichment
        self.mcp_search = mcp_search
        self.usd_per_credit = float(usd_per_credit)
        self.mcp_tools = tuple(tools) if tools else None

    def _make_mcp(self) -> FirecrawlMcp:
        return FirecrawlMcp.from_env(tools=self.mcp_tools, shared=True)

    def search_request(self, query, max_results):
        body: dict[str, Any] = {"query": query, "limit": max_results}
        if self.enrichment:
            body["enrichment"] = True
        return HttpRequest("POST", "https://api.firecrawl.dev/v2/search",
                           json_headers(Authorization=f"Bearer {env('FIRECRAWL_API_KEY')}"), body)

    def parse_hits(self, payload, max_results):
        data = payload.get("data") or {}
        rows = (data.get("web") or data.get("results") or []) if isinstance(data, dict) else data
        web = dedupe([hit(i.get("url") or i.get("link"), i.get("title"), i.get("description") or i.get("snippet"))
                      for i in rows or [] if isinstance(i, dict)], max_results)
        if not self.enrichment or not isinstance(data, dict):
            return web
        return additional_hits(data.get("additionalResults")) + web

    def search(self, query: str, *, max_results: int = 10, live: bool = False,
               objective: str | None = None) -> VendorCall:
        if not self.mcp_search:
            return super().search(query, max_results=max_results, live=live, objective=objective)
        return self._mcp_search(query, max_results=max_results, live=live, objective=objective)

    def _mcp_search(self, query: str, *, max_results: int = 10, live: bool = False,
                    objective: str | None = None) -> VendorCall:
        """Single-query MCP search used by warm-up and live-lookup (`live=True`).

        Reuses the shared initialized MCP session so `live_collect` avoids repeating 3 handshake RPCs per item, while
        including any actual handshake latency honestly in `latency_ms`. When `live=True`, also reads the live
        structured equity quote from Alexandria (`finance-yahoo-com/equities/quote`) when a ticker can be resolved
        from explicit ticker wordings or verified quote URLs, placing the quote card ahead of web hits.
        """
        args = {"query": query, "limit": max_results, "objective": objective or query}
        try:
            mcp = self._make_mcp()
            search_call = mcp.call("firecrawl_search", args)
        except McpConnectionError as exc:
            return VendorCall(
                status="error",
                latency_ms=exc.latency_ms,
                raw_request={"tool": "firecrawl_search", "arguments": args},
                raw_response=None,
                error=str(exc),
                attempts=[{"attempt": 1, "status_code": exc.http_status or None,
                           "latency_ms": exc.latency_ms, "connect_ms": 0}],
                cost_usd=0.0,
                hits=[],
            )

        search_handshake = int(getattr(search_call, "handshake_ms", 0) or 0)
        if search_call.is_error:
            return VendorCall(
                status="error",
                latency_ms=search_call.total_ms + search_handshake,
                raw_request={"tool": "firecrawl_search", "arguments": args},
                raw_response=search_call.raw,
                error=search_call.error,
                attempts=[{"attempt": search_call.attempts, "status_code": search_call.http_status or None,
                           "latency_ms": search_call.latency_ms + search_handshake, "connect_ms": search_call.connect_ms}],
                cost_usd=0.0,
                hits=[],
            )

        payload = parse_mcp_json(search_call.text, search_call.raw)
        web_hits = parse_mcp_search_hits(search_call.text, search_call.raw, max_results)

        search_credits, _ = extract_mcp_credits_detail(
            search_call.text, "firecrawl_search", raw=search_call.raw, arguments=args,
        )
        total_credits: float | None = search_credits if search_credits is not None else 0.0
        total_latency_ms = search_call.latency_ms + search_handshake
        total_elapsed_ms = search_call.total_ms + search_handshake
        total_connect_ms = search_call.connect_ms
        raw_response: Any = payload if payload else search_call.raw
        hits = web_hits

        if live and "alexandria_library_read" in mcp.tools:
            ticker = extract_ticker(query, web_hits)
            if ticker:
                quote_args = {
                    "calls": [{
                        "provider": "finance-yahoo-com",
                        "capability": "equities/quote",
                        "options": {"symbol": ticker},
                    }],
                    "objective": objective or query,
                }
                quote_call = mcp.call("alexandria_library_read", quote_args)
                quote_handshake = int(getattr(quote_call, "handshake_ms", 0) or 0)
                total_latency_ms += quote_call.latency_ms + quote_handshake
                total_elapsed_ms += quote_call.total_ms + quote_handshake
                total_connect_ms += quote_call.connect_ms
                if not quote_call.is_error:
                    quote_payload = parse_mcp_json(quote_call.text, quote_call.raw)
                    cards = alexandria_quote_hits(quote_payload)
                    if cards:
                        hits = cards + web_hits
                    quote_credits, _ = extract_mcp_credits_detail(
                        quote_call.text, "alexandria_library_read", raw=quote_call.raw, arguments=quote_args,
                    )
                    if quote_credits is None:
                        total_credits = None
                    elif total_credits is not None:
                        total_credits += quote_credits
                    raw_response = {"search": payload, "alexandria_quote": quote_payload}

        cost_usd = round(total_credits * self.usd_per_credit, 6) if total_credits is not None else None
        return VendorCall(
            status="ok",
            latency_ms=total_elapsed_ms,
            raw_request={"tool": "firecrawl_search", "arguments": args},
            raw_response=raw_response,
            error=None,
            attempts=[{"attempt": search_call.attempts, "status_code": search_call.http_status or None,
                       "latency_ms": total_latency_ms, "connect_ms": total_connect_ms}],
            cost_usd=cost_usd,
            hits=hits,
        )

    def fetch_request(self, url, objective, max_chars):
        return HttpRequest("POST", "https://api.firecrawl.dev/v2/scrape",
                           json_headers(Authorization=f"Bearer {env('FIRECRAWL_API_KEY')}"),
                           {"url": url, "formats": ["markdown"], "onlyMainContent": True})

    def parse_page(self, payload, url):
        item = (payload or {}).get("data") or {}
        meta = item.get("metadata") or {}
        return item.get("markdown") or "", meta.get("sourceURL") or url, meta.get("title") or ""


def parse_mcp_json(text: str, raw: Any) -> dict[str, Any]:
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except (TypeError, json.JSONDecodeError):
        pass
    if isinstance(raw, dict) and isinstance(raw.get("structuredContent"), dict):
        return raw["structuredContent"]
    return {}


def parse_mcp_search_hits(text: str, raw: Any, max_results: int) -> list[dict[str, Any]]:
    """Parse MCP `firecrawl_search` output into OpenFinSearch hit dicts with publication dates attached."""
    payload = parse_mcp_json(text, raw)
    data = payload.get("data") or {}
    rows = (data.get("web") or data.get("results") or []) if isinstance(data, dict) else data
    web = dedupe([hit(i.get("url") or i.get("link"), i.get("title"), i.get("description") or i.get("snippet"))
                  for i in rows or [] if isinstance(i, dict)], max_results)
    hits = (additional_hits(data.get("additionalResults")) + web) if (isinstance(data, dict) and data.get("additionalResults")) else web
    dates = result_dates(payload)
    for h in hits:
        if dates.get(h.get("url")):
            h["published"] = dates[h["url"]]
    return hits


def parse_alexandria_hits(text: str, raw: Any) -> list[dict[str, Any]]:
    """Extract compact hit entries from an `alexandria_library_read` reply for `SearchRecord.hits`."""
    payload = parse_mcp_json(text, raw)
    data = payload.get("data") if isinstance(payload, dict) else None
    entries = data.get("alexandria") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        return []
    out: list[dict[str, Any]] = []
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict) or entry.get("error"):
            continue
        provider = str(entry.get("provider") or "alexandria")
        capability = str(entry.get("capability") or "read")
        body = entry.get("data") if entry.get("data") is not None else entry.get("records")
        url = ""
        if isinstance(body, dict):
            url = str(body.get("source_url") or body.get("url") or "").strip()
        if not url:
            url = f"{ALEXANDRIA_CARD_URL}/{provider}/{capability}/{i}"
        snippet = json.dumps(body, ensure_ascii=False)[:1000] if body is not None else ""
        out.append(hit(url, f"{provider}/{capability}", snippet,
                       {"source": "alexandria", "provider": provider, "capability": capability}))
    return out


def _normalize_ticker(raw: str) -> str | None:
    sym = raw.strip().upper()
    if not sym or sym in _EXPLICIT_NON_TICKERS or _OPTION_SYMBOL.search(sym):
        return None
    # Convert only US single-letter share-class dots (e.g. BRK.B -> BRK-B); keep exchange suffixes (MC.PA, 1211.HK, 7203.T).
    sym = _US_SHARE_CLASS_DOT.sub(r"\1-\2", sym)
    return sym


def _company_tokens(query: str) -> set[str]:
    """Meaningful lower-case company-name tokens in a `{name}`-only live-lookup query."""
    tokens: set[str] = set()
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9&'-]*", query or ""):
        low = tok.lower()
        if len(low) >= 2 and low not in _QUERY_STOP_WORDS and not low.isdigit():
            tokens.add(low)
    return tokens


def _hit_matches_company(h: dict[str, Any], company_tokens: set[str], symbol: str) -> bool:
    if not company_tokens:
        return False
    raw_text = str(h.get("title") or "").strip() or str(h.get("snippet") or "")
    # Strip the parenthesized ticker symbol (e.g. "(BYD)" in "Boyd Gaming Corporation (BYD)") so a ticker
    # collision cannot masquerade as a company-name match.
    cleaned = re.sub(rf"\(\s*{re.escape(symbol)}\s*\)", " ", raw_text, flags=re.IGNORECASE).lower()
    return any(re.search(rf"\b{re.escape(tok)}\b", cleaned) for tok in company_tokens)


def extract_ticker(query: str, web_hits: list[dict[str, Any]] | None = None) -> str | None:
    """Resolve an equity ticker symbol from explicit ticker wordings or verified quote URLs in `web_hits`.

    Never matches a bare leading uppercase word (`BYD Company`, `TSMC ...`, `LVMH ...`), preventing wrong-ticker
    collisions. On `{name}`-only wordings, resolves a ticker only from Yahoo Finance / StockAnalysis quote URLs
    whose hit title or snippet matches a company-name token from the query.
    """
    q = (query or "").strip()
    if m := _PAREN_TICKER.search(q):
        if sym := _normalize_ticker(m.group(1)):
            return sym
    if m := _WHAT_DID_TICKER.search(q):
        if sym := _normalize_ticker(m.group(1)):
            return sym
    if m := _EXPLICIT_SLOT_TICKER.match(q):
        if sym := _normalize_ticker(m.group(1)):
            return sym

    tokens = _company_tokens(q)
    for h in web_hits or []:
        url = str(h.get("url") or "")
        for pat in (_YAHOO_QUOTE_URL, _STOCKANALYSIS_URL):
            if m := pat.search(url):
                raw_sym = m.group(1)
                if not _hit_matches_company(h, tokens, raw_sym):
                    continue
                if sym := _normalize_ticker(raw_sym):
                    return sym
    return None


def _fmt_et_ms(ms: Any) -> str:
    if isinstance(ms, bool) or not isinstance(ms, (int, float)) or ms <= 0:
        return ""
    try:
        dt = datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).astimezone(_ET)
        return dt.strftime("%Y-%m-%d %H:%M:%S ET")
    except (OverflowError, OSError, ValueError):
        return ""


def alexandria_quote_hits(payload: Any) -> list[dict[str, Any]]:
    """Format an Alexandria `finance-yahoo-com/equities/quote` response as a structured hit card.

    Distinguishes regular-session close (`session` in `post`/`closed` or `market_state` in `POST`/`POSTPOST`/`CLOSED`)
    from intraday quotes (`regular`) and after-hours trades (`post_market`) with explicit New York timestamps.
    """
    data = payload.get("data") if isinstance(payload, dict) else None
    entries = data.get("alexandria") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        return []
    hits = []
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("error"):
            continue
        q = entry.get("data")
        if not isinstance(q, dict):
            continue
        symbol = str(q.get("symbol") or "").strip()
        reg_price = q.get("regular_market_price")
        if reg_price is None:
            reg_price = q.get("price")
        if not symbol or reg_price is None:
            continue
        name = str(q.get("name") or q.get("short_name") or symbol).strip()
        currency = str(q.get("currency") or "USD").strip()
        session = str(q.get("session") or "").lower()
        market_state = str(q.get("market_state") or "").upper()
        closed_session = session in ("post", "closed") or market_state in ("POST", "POSTPOST", "CLOSED")
        market_ts = _fmt_et_ms(q.get("market_time_ms"))
        observed_ts = _fmt_et_ms(q.get("observed_at_ms"))

        parts = [f"{name} ({symbol})"]
        if q.get("exchange_name"):
            parts[0] += f" [{q['exchange_name']}]"
        if closed_session:
            ts_note = f" as of {market_ts}" if market_ts else ""
            parts.append(f"Regular-session closing price: {reg_price} {currency}{ts_note} "
                         f"(session={session or 'closed'}, market_state={market_state or 'CLOSED'}).")
        else:
            ts_note = f" as of {market_ts}" if market_ts else ""
            parts.append(f"Regular-session intraday price (market open): {reg_price} {currency}{ts_note} "
                         f"(session={session or 'regular'}, market_state={market_state or 'REGULAR'}).")
        if q.get("previous_close") is not None:
            parts.append(f"Previous close: {q['previous_close']} {currency}.")
        if q.get("open") is not None and q.get("day_low") is not None and q.get("day_high") is not None:
            parts.append(f"Open: {q['open']}, Day range: {q['day_low']}-{q['day_high']}.")
        if q.get("volume") is not None:
            parts.append(f"Volume: {q['volume']}.")
        post = q.get("post_market")
        if isinstance(post, dict) and post.get("price") is not None:
            post_ts = _fmt_et_ms(post.get("time_ms"))
            parts.append(f"After-hours (post-market, not official close): {post['price']} {currency}"
                         + (f" at {post_ts}." if post_ts else "."))
        if q.get("stale"):
            parts.append("Warning: quote marked stale (>7 days old).")
            ldc = q.get("latest_daily_close")
            if isinstance(ldc, dict):
                parts.append(f"Latest daily close: {json.dumps(ldc, ensure_ascii=False)}.")
        if observed_ts:
            parts.append(f"Observed: {observed_ts}.")
        parts.append("(Alexandria structured data card from finance-yahoo-com/equities/quote; not a web page.)")

        url = str(q.get("source_url") or f"{ALEXANDRIA_CARD_URL}/finance-yahoo-com/equities/quote/{symbol}").strip()
        hits.append(hit(
            url,
            f"{name} ({symbol}) live quote (Yahoo Finance via Alexandria)",
            " ".join(parts),
            {"source": "alexandria", "provider": "finance-yahoo-com", "capability": "equities/quote", "symbol": symbol},
        ))
    return hits


def additional_hits(items: Any) -> list[dict[str, Any]]:
    """`data.additionalResults` as hits, ahead of the web results and outside the `limit` cap (Firecrawl returns
    them in addition to it). Kept even when a web hit has the same URL (different content); one without a URL keeps
    its text under a placeholder URL, and one without text is passed as its JSON so nothing it returned is lost."""
    hits = []
    for i, item in enumerate(items if isinstance(items, list) else []):
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or item.get("link") or item.get("attachedToUrl") or "").strip()
        text = item.get("description") or item.get("snippet") or item.get("content") or item.get("markdown") or item.get("summary")
        if not text:
            text = json.dumps({k: v for k, v in item.items() if k not in ("url", "link", "title")}, ensure_ascii=False)
        hits.append(hit(url or f"{ADDITIONAL_URL}/{i}", item.get("title"), text, {"source": "additionalResults"}))
    return hits
