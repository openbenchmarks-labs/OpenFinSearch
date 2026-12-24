"""Unit tests for the Firecrawl MCP (Scout + Alexandria) setup across all OpenFinSearch tracks."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace as NS

from harness import adapters, live_collect
from harness.adapters.firecrawl import alexandria_quote_hits, extract_ticker
from harness.agent import RunResult, _run_mcp, run_agent
from harness.firecrawl_mcp import (
    MAX_TOOL_DESCRIPTION,
    FirecrawlMcp,
    McpCall,
    McpConnectionError,
    clear_shared_sessions,
    extract_mcp_credits,
    extract_mcp_credits_detail,
)
from judge.board_summary import compute_summary


def _fn_call(name: str, args: dict, cid: str):
    return NS(type="function_call", name=name, arguments=json.dumps(args), call_id=cid, id=cid)


class _ScriptedModel:
    def __init__(self, turns):
        self.turns = list(turns)
        self.seen = []
        self.responses = self

    def create(self, **kw):
        self.seen.append(kw | {"input": list(kw["input"])})
        out = self.turns.pop(0)
        usage = NS(
            input_tokens=100,
            output_tokens=20,
            output_tokens_details=NS(reasoning_tokens=5),
            input_tokens_details=NS(cached_tokens=10),
        )
        if isinstance(out, str):
            return NS(output=[], output_text=out, model="gpt-6-luna", usage=usage)
        return NS(output=out, output_text="", model="gpt-6-luna", usage=usage)


class _FakeMcp:
    def __init__(
        self,
        responses,
        *,
        tools=None,
        instructions="Prefer Alexandria providers for structured financial data.",
        connect_ms=0,
    ):
        self._responses = list(responses)
        self.tools = tuple(tools or (
            "firecrawl_search",
            "firecrawl_scrape",
            "alexandria_library_search",
            "alexandria_library_read",
        ))
        self._instructions = instructions
        self._connect_ms = connect_ms
        self.connect_calls = 0
        self.calls: list[tuple[str, dict]] = []

    def connect(self):
        self.connect_calls += 1
        return self._connect_ms if self.connect_calls == 1 else 0

    def tool_specs(self, *, allow_fetch: bool = False, max_results: int | None = None):
        limit_schema = {"type": "integer", "maximum": max_results or 100}
        specs = [
            {"type": "function", "name": "firecrawl_search", "description": "Search web",
             "parameters": {"type": "object", "properties": {
                 "query": {"type": "string"}, "objective": {"type": "string"}, "limit": limit_schema,
             }}, "strict": False},
            {"type": "function", "name": "alexandria_library_search", "description": "Browse Alexandria catalogue",
             "parameters": {"type": "object", "properties": {"command": {"type": "string"}, "objective": {"type": "string"}}}, "strict": False},
            {"type": "function", "name": "alexandria_library_read", "description": "Run Alexandria provider capabilities",
             "parameters": {"type": "object", "properties": {"calls": {"type": "array"}, "objective": {"type": "string"}}}, "strict": False},
        ]
        if allow_fetch:
            specs.insert(1, {
                "type": "function", "name": "firecrawl_scrape", "description": "Scrape URL",
                "parameters": {"type": "object", "properties": {"url": {"type": "string"}, "objective": {"type": "string"}}}, "strict": False,
            })
        return specs

    def system_instructions(self, *, allow_fetch: bool = False):
        return self._instructions

    def is_free(self, name: str) -> bool:
        return name == "alexandria_library_search"

    def is_fetch(self, name: str) -> bool:
        return name == "firecrawl_scrape"

    def call(self, name: str, arguments: dict) -> McpCall:
        self.calls.append((name, arguments))
        return self._responses.pop(0)


def test_firecrawl_mcp_registered_alongside_firecrawl():
    assert {"firecrawl", "firecrawl_mcp"} <= set(adapters.BOARD_VENDORS)
    plain = adapters.get("firecrawl")
    mcp = adapters.get("firecrawl_mcp")
    assert plain.enrichment is True and plain.mcp_search is False
    assert plain.search_unit_cost_usd == 0.00166 and plain.fetch_unit_cost_usd == 0.00083
    assert mcp.mcp_search is True and mcp.native_fetch is True
    assert mcp.usd_per_credit == 0.00083
    assert mcp.search_unit_cost_usd == 0.00166 and mcp.fetch_unit_cost_usd == 0.00083
    assert adapters.required_env(["firecrawl_mcp"]) == ["FIRECRAWL_API_KEY"]
    assert mcp.mcp_tools == (
        "firecrawl_search",
        "firecrawl_scrape",
        "alexandria_library_search",
        "alexandria_library_read",
    )
    assert live_collect.limit_for("firecrawl_mcp") is live_collect.limit_for("firecrawl")


def test_mcp_transport_sse_retries_limit_cap_and_session_header(monkeypatch):
    monkeypatch.delenv("FIRECRAWL_MCP_INSTRUCTIONS", raising=False)
    sent_headers = []
    replies = [
        NS(status_code=200, headers={"Mcp-Session-Id": "sess-1"},
           text='event: message\r\ndata: {"jsonrpc":"2.0","id":1,"result":{"instructions":"Use Alexandria first."}}\r\n\r\n'),
        NS(status_code=202, headers={}, text=""),
        NS(status_code=200, headers={}, text=json.dumps({
            "jsonrpc": "2.0", "id": 2,
            "result": {"tools": [
                {"name": "firecrawl_search", "description": "Web search", "inputSchema": {
                    "$schema": "http://json-schema.org/draft-07/schema#", "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer", "maximum": 100},
                        "categories": {"type": "array", "items": {"type": "string"}},
                        "lane": {"type": "string", "enum": ["instant", "ultra"]},
                        "scrapeOptions": {"type": "object"},
                    },
                }},
                {"name": "firecrawl_scrape", "description": "Scrape URL", "inputSchema": {"type": "object", "properties": {"url": {"type": "string"}}}},
                {"name": "alexandria_library_search", "description": "Browse catalogue", "inputSchema": {"type": "object", "properties": {"command": {"type": "string"}}}},
                {"name": "alexandria_library_read", "description": "Run providers", "inputSchema": {"type": "object", "properties": {"calls": {"type": "array"}}}},
            ]},
        })),
        NS(status_code=503, headers={}, text="upstream busy"),
        NS(status_code=200, headers={}, text=json.dumps({
            "jsonrpc": "2.0", "id": 3,
            "result": {"content": [{"type": "text", "text": json.dumps({"creditsUsed": 2, "data": {"web": []}})}], "isError": False},
        })),
    ]

    def fake_request(**kw):
        sent_headers.append(dict(kw["headers"]))
        return replies.pop(0)

    slept = []
    mcp = FirecrawlMcp(api_key="fc-test", request_fn=fake_request, sleep_fn=slept.append)
    specs_search = mcp.tool_specs(allow_fetch=False, max_results=10)
    assert [s["name"] for s in specs_search] == ["firecrawl_search", "alexandria_library_search", "alexandria_library_read"]
    assert "$schema" not in specs_search[0]["parameters"]
    assert "scrapeOptions" not in specs_search[0]["parameters"]["properties"]
    assert "limit" not in specs_search[0]["parameters"]["properties"]
    assert "categories" not in specs_search[0]["parameters"]["properties"]
    assert "lane" not in specs_search[0]["parameters"]["properties"]
    # Cached server specs remain intact when allow_fetch=True is requested later (categories/lane still stripped)
    specs_fetch = mcp.tool_specs(allow_fetch=True)
    assert "firecrawl_scrape" in [s["name"] for s in specs_fetch]
    assert "scrapeOptions" in specs_fetch[0]["parameters"]["properties"]
    assert "limit" in specs_fetch[0]["parameters"]["properties"]
    assert "categories" not in specs_fetch[0]["parameters"]["properties"]
    assert "lane" not in specs_fetch[0]["parameters"]["properties"]
    # Default FIRECRAWL_MCP_INSTRUCTIONS="0" omits server initialize instructions; opt-in via "1" includes them.
    assert mcp.system_instructions(allow_fetch=False) == ""
    monkeypatch.setenv("FIRECRAWL_MCP_INSTRUCTIONS", "1")
    assert mcp.system_instructions(allow_fetch=False) == "Use Alexandria first."

    res = mcp.call("firecrawl_search", {"query": "AAPL 10-K", "objective": "Find AAPL 10-K"})
    assert not res.is_error and res.attempts == 2 and slept == [1]
    assert sent_headers[-1]["Mcp-Session-Id"] == "sess-1"
    assert sent_headers[-1]["Authorization"] == "Bearer fc-test"


def test_sse_parsing_preserves_unicode_line_separators_and_ignores_keepalives():
    """C7: U+2028/U+2029 inside JSON strings must not split SSE lines; non-JSON keepalives like [DONE] are skipped."""
    text_with_u2028 = "Revenue\u2028line 1\u2029line 2"
    rpc_payload = json.dumps({
        "jsonrpc": "2.0",
        "id": 1,
        "result": {"content": [{"type": "text", "text": json.dumps({"note": text_with_u2028, "creditsUsed": 2})}], "isError": False},
    }, ensure_ascii=False)
    sse_body = (
        ": comment keepalive\r\n"
        "data: ping\r\n"
        "data: \r\n"
        f"data: {rpc_payload}\r\n"
        "data: [DONE]\r\n\r\n"
    )
    mcp = FirecrawlMcp(
        api_key="fc-test",
        request_fn=lambda **_: NS(status_code=200, headers={}, text=sse_body),
    )
    mcp._specs = [{"name": n, "inputSchema": {"type": "object", "properties": {}}} for n in mcp.tools]

    res = mcp.call("firecrawl_search", {"query": "q", "objective": "o"})
    assert not res.is_error
    parsed = json.loads(res.text)
    assert parsed["note"] == text_with_u2028


def test_shared_session_single_flight_handshake_and_session_expiry_reconnect(monkeypatch):
    """C5: Concurrent workers share one initialized MCP session and reconnect once on HTTP 404 session expiry."""
    clear_shared_sessions()
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-shared-key")
    c1 = FirecrawlMcp.from_env(shared=True)
    c2 = FirecrawlMcp.from_env(shared=True)
    assert c1 is c2

    methods_seen: list[str] = []
    lock = threading.Lock()
    expired_once = {"done": False}

    def fake_request(**kw):
        body = kw["json"]
        method = body["method"]
        req_id = body.get("id")
        with lock:
            methods_seen.append(method)
        if method == "initialize":
            return NS(status_code=200, headers={"Mcp-Session-Id": f"sess-{len(methods_seen)}"},
                      text=json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"instructions": "inst"}}))
        if method == "notifications/initialized":
            return NS(status_code=202, headers={}, text="")
        if method == "tools/list":
            return NS(status_code=200, headers={}, text=json.dumps({
                "jsonrpc": "2.0", "id": req_id,
                "result": {"tools": [{"name": n, "description": n, "inputSchema": {"type": "object", "properties": {}}} for n in c1.tools]},
            }))
        if method == "tools/call":
            with lock:
                should_expire = not expired_once["done"] and body["params"]["arguments"].get("trigger_expire")
                if should_expire:
                    expired_once["done"] = True
            if should_expire:
                return NS(status_code=404, headers={}, text="Session not found")
            return NS(status_code=200, headers={}, text=json.dumps({
                "jsonrpc": "2.0", "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps({"creditsUsed": 2, "data": {"web": []}})}], "isError": False},
            }))
        raise AssertionError(f"unexpected method {method}")

    c1.request_fn = fake_request
    c1.sleep_fn = lambda _: None

    # 8 concurrent threads call connect() -> only ONE initialize + tools/list handshake runs
    errors = []
    def worker():
        try:
            c1.connect()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert methods_seen.count("initialize") == 1
    assert methods_seen.count("tools/list") == 1

    # Expired session on tools/call triggers exactly one reconnect + retry
    res = c1.call("firecrawl_search", {"query": "q", "objective": "o", "trigger_expire": True})
    assert not res.is_error
    assert methods_seen.count("initialize") == 2
    assert methods_seen.count("tools/list") == 2
    clear_shared_sessions()


def test_long_tool_descriptions_respect_1024_cap_and_preserve_tail(monkeypatch):
    monkeypatch.delenv("FIRECRAWL_MCP_INSTRUCTIONS", raising=False)
    tail_marker = "Authenticated search combines web results and Alexandria provider matches."
    long_desc = ("Financial web search guidance. " * 45) + tail_marker
    assert len(long_desc) > MAX_TOOL_DESCRIPTION

    mcp = FirecrawlMcp(api_key="fc-test", tools=("firecrawl_search", "firecrawl_scrape"))
    mcp.instructions = "Base server instructions."
    mcp._specs = [
        {"name": "firecrawl_search", "description": long_desc, "inputSchema": {"type": "object", "properties": {}}},
        {"name": "firecrawl_scrape", "description": ("Scrape " * 250) + "FETCH_TAIL", "inputSchema": {"type": "object", "properties": {}}},
    ]

    specs = mcp.tool_specs(allow_fetch=False)
    assert [s["name"] for s in specs] == ["firecrawl_search"]
    assert len(specs[0]["description"]) <= MAX_TOOL_DESCRIPTION
    assert specs[0]["description"].endswith("…")
    assert tail_marker not in specs[0]["description"]

    # Default ("0"): omit server initialize instructions, but ALWAYS preserve clipped tool-description tails
    instructions = mcp.system_instructions(allow_fetch=False)
    assert "Base server instructions." not in instructions
    assert "firecrawl_search (continued):" in instructions
    assert tail_marker in instructions
    assert "FETCH_TAIL" not in instructions

    instructions_with_fetch = mcp.system_instructions(allow_fetch=True)
    assert "FETCH_TAIL" in instructions_with_fetch

    # Opt-in ("1"): include both server initialize instructions and clipped tails
    monkeypatch.setenv("FIRECRAWL_MCP_INSTRUCTIONS", "1")
    instructions_opt_in = mcp.system_instructions(allow_fetch=False)
    assert "Base server instructions." in instructions_opt_in
    assert "firecrawl_search (continued):" in instructions_opt_in
    assert tail_marker in instructions_opt_in


def test_extract_mcp_credits_covers_all_response_shapes_and_c6_fallbacks(caplog):
    assert extract_mcp_credits(json.dumps({"creditsUsed": 7}), "firecrawl_search") == 7.0
    assert extract_mcp_credits(json.dumps({"creditsCost": 5}), "alexandria_library_read") == 5.0
    assert extract_mcp_credits(json.dumps({"credits_used": 3}), "firecrawl_scrape") == 3.0
    assert extract_mcp_credits(json.dumps({"credits": 10}), "alexandria_library_read") == 10.0
    assert extract_mcp_credits(json.dumps({"metadata": {"creditsUsed": 1}}), "firecrawl_scrape") == 1.0
    assert extract_mcp_credits(json.dumps({"data": {"metadata": {"creditsUsed": 4}}}), "firecrawl_scrape") == 4.0
    assert extract_mcp_credits(
        json.dumps({"data": {"alexandria": [{"creditsCost": 5}, {"creditsCost": 30}]}}),
        "alexandria_library_read",
    ) == 35.0
    assert extract_mcp_credits(
        json.dumps({"providers": [{"name": "a", "credits": 4}, {"name": "b", "credits": 6}]}),
        "alexandria_library_read",
    ) == 10.0
    assert extract_mcp_credits("non-json text", "alexandria_library_read", raw={"structuredContent": {"creditsCost": 5}}) == 5.0
    assert extract_mcp_credits(json.dumps({"creditsUsed": True}), "firecrawl_search") == 2.0
    # C6: firecrawl_search fallback scales with ceil(limit / 10) * 2
    assert extract_mcp_credits("not json", "firecrawl_search") == 2.0
    assert extract_mcp_credits("not json", "firecrawl_search", arguments={"limit": 10}) == 2.0
    assert extract_mcp_credits("not json", "firecrawl_search", arguments={"limit": 15}) == 4.0
    assert extract_mcp_credits("not json", "firecrawl_search", arguments={"limit": 25}) == 6.0
    assert extract_mcp_credits("not json", "firecrawl_scrape") == 1.0
    assert extract_mcp_credits("not json", "alexandria_library_search") == 0.0
    # C6: paid variable tool (alexandria_library_read) missing credits never silently falls back to 0.0
    with caplog.at_level("WARNING"):
        credits, reported = extract_mcp_credits_detail(json.dumps({"data": {"alexandria": [{"data": {"x": 1}}]}}), "alexandria_library_read")
    assert credits is None and reported is False
    assert any("no reported credits" in rec.message for rec in caplog.records)


def test_missing_alexandria_tools_on_http_200_classifies_as_account_error():
    replies = [
        NS(status_code=200, headers={}, text=json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"instructions": ""}})),
        NS(status_code=202, headers={}, text=""),
        NS(status_code=200, headers={}, text=json.dumps({
            "jsonrpc": "2.0", "id": 2,
            "result": {"tools": [{"name": "firecrawl_search"}, {"name": "firecrawl_scrape"}]},
        })),
    ]
    mcp = FirecrawlMcp(api_key="bad-key", request_fn=lambda **_: replies.pop(0))
    try:
        mcp.connect()
        raise AssertionError("expected McpConnectionError")
    except McpConnectionError as exc:
        assert live_collect.error_class("error", str(exc)) == "account"


def test_mcp_tool_account_errors_on_http_200_classify_as_account():
    replies = [
        NS(status_code=200, headers={}, text=json.dumps({
            "jsonrpc": "2.0", "id": 1,
            "result": {"content": [{"type": "text", "text": "API key is invalid or revoked"}], "isError": True},
        })),
        NS(status_code=200, headers={}, text=json.dumps({
            "jsonrpc": "2.0", "id": 2,
            "result": {"content": [{"type": "text", "text": "Insufficient credits to execute provider"}], "isError": True},
        })),
    ]
    mcp = FirecrawlMcp(api_key="fc-test", request_fn=lambda **_: replies.pop(0))
    mcp._specs = [{"name": n, "inputSchema": {"type": "object", "properties": {}}} for n in mcp.tools]

    r1 = mcp.call("firecrawl_search", {"query": "q", "objective": "o"})
    r2 = mcp.call("alexandria_library_read", {"calls": [], "objective": "o"})
    assert r1.is_error and live_collect.error_class("error", r1.error) == "account"
    assert r2.is_error and live_collect.error_class("error", r2.error) == "account"


def test_run_mcp_historical_limit_parity_connect_timing_hits_and_board_summary():
    """C2, C5, C8: default/clamped limit=10, honest connect timing in wall_ms & search_ms, populated SearchRecord.hits."""
    mcp = _FakeMcp([
        McpCall("alexandria_library_search", {"command": "cat /library/finance/sec-gov/filings/concept.md"},
                "contract text", False, 200, 15, total_ms=15),
        McpCall("firecrawl_search", {"query": "Acme 2Q26 revenue", "objective": "Find Acme 2Q26 revenue"},
                json.dumps({"creditsUsed": 2, "data": {"web": [
                    {"url": "https://sec.gov/acme-10q", "title": "Acme 10-Q", "description": "Rev $1.234B", "publishedDate": "2026-07-30"},
                ]}}),
                False, 200, 40, total_ms=40),
        McpCall("alexandria_library_read", {"calls": [{"provider": "sec-gov", "capability": "filings/concept", "options": {"ticker": "ACME"}}]},
                json.dumps({"creditsCost": 5, "data": {"alexandria": [
                    {"provider": "sec-gov", "capability": "filings/concept", "data": {"value": 1234000000, "source_url": "https://data.sec.gov/api/xbrl/acme"}},
                ]}}),
                False, 200, 35, total_ms=35),
    ], connect_ms=50)
    model = _ScriptedModel([
        [
            _fn_call("alexandria_library_search", {"command": "cat /library/finance/sec-gov/filings/concept.md", "objective": "Read SEC contract"}, "c1"),
            # Omitted limit must default to 10; scrapeOptions must be stripped in search-only mode
            _fn_call("firecrawl_search", {"query": "Acme 2Q26 revenue", "objective": "Find Acme 2Q26 revenue", "scrapeOptions": {"formats": ["markdown"]}}, "c2"),
        ],
        [
            _fn_call("alexandria_library_read", {"calls": [{"provider": "sec-gov", "capability": "filings/concept", "options": {"ticker": "ACME"}}], "objective": "Read XBRL revenue"}, "c3"),
        ],
        "Answer: $1,234 million\nSources: https://sec.gov/acme-10q",
    ])
    run = RunResult("q1", "firecrawl_mcp", "single_s2", 2, 0, "gpt-6-luna")
    conv = [
        {"role": "system", "content": "Today's date is 2026-12-22."},
        {"role": "user", "content": "What was Acme's 2Q26 revenue?"},
    ]
    res = _run_mcp(run, model, conv, "high", vendor="firecrawl_mcp", mcp=mcp)

    assert res.finished and res.answer.startswith("Answer: $1,234 million")
    assert len(res.catalog_lookups) == 1 and res.catalog_lookups[0]["cost_usd"] == 0.0
    assert len(res.searches) == 2
    assert res.searches[0].cost_usd == round(2 * 0.00083, 6)
    assert res.searches[1].cost_usd == round(5 * 0.00083, 6)
    assert res.searches[1].query == "alexandria_library_read: sec-gov/filings/concept"
    # C2: default limit=10 injected and scrapeOptions stripped
    assert mcp.calls[1][1]["limit"] == 10
    assert "scrapeOptions" not in mcp.calls[1][1]
    # C8: SearchRecord.hits populated cleanly for both search and alexandria_library_read
    assert res.searches[0].hits[0]["url"] == "https://sec.gov/acme-10q"
    assert res.searches[0].hits[0]["published"] == "2026-07-30"
    assert res.searches[1].hits[0]["url"] == "https://data.sec.gov/api/xbrl/acme"
    # C5: connect latency (50ms) folded into both wall_ms (50 + 40 + 35 = 125) and search_ms (90 + 35 = 125)
    assert res.wall_ms == res.llm_ms + 125
    assert res.searches[0].latency_ms == 90
    assert res.to_dict()["search_ms"] == 125
    # tools withdrawn once max_searches=2 paid operations have run
    assert model.seen[2]["tools"] == []

    row = res.to_dict() | {"repeat": 0, "task": "historical-lookup", "correct": True, "llm_cost_usd": 0.001, "judge_cost_usd": 0.01}
    assert row["n_searches"] == 2
    assert row["vendor_cost_usd"] == round(7 * 0.00083, 6)
    summary = compute_summary([row])
    assert summary["cells"][0]["accuracy"] == 1.0
    assert summary["cost"][("firecrawl_mcp", "vendor_api")] == round(7 * 0.00083, 6)


def test_run_mcp_clamps_high_limit_and_tight_free_lookup_cap_on_1_search_track():
    """C2: limit > 10 clamped to 10; free lookup cap is max(2, max_searches)=2 on 1-search live-filings."""
    mcp = _FakeMcp([
        McpCall("alexandria_library_search", {"command": "ls /library/finance/sec-gov"}, "filings/", False, 200, 10, total_ms=10),
        McpCall("alexandria_library_search", {"command": "cat /library/finance/sec-gov/filings/sections.md"}, "contract", False, 200, 10, total_ms=10),
        McpCall("firecrawl_search", {"query": "Acme 8-K", "limit": 10},
                json.dumps({"creditsUsed": 2, "data": {"web": [{"url": "https://sec.gov/8k", "title": "8-K", "description": "$5.2M"}]}}),
                False, 200, 25, total_ms=25),
    ])
    model = _ScriptedModel([
        [_fn_call("alexandria_library_search", {"command": "ls /library/finance/sec-gov", "objective": "Find SEC tools"}, "c1")],
        [_fn_call("alexandria_library_search", {"command": "cat /library/finance/sec-gov/filings/sections.md", "objective": "Read contract"}, "c2")],
        # 3rd free lookup on 1-search track -> refused by tight cap max(2, 1) = 2
        [_fn_call("alexandria_library_search", {"command": "ls /library/finance/fiscal-ai", "objective": "Browse more"}, "c3")],
        # Attempt 2 capabilities on 1-search budget -> refused
        [_fn_call("alexandria_library_read", {"calls": [
            {"provider": "sec-gov", "capability": "filings/filings"},
            {"provider": "sec-gov", "capability": "filings/sections"},
        ], "objective": "Read filing"}, "c4")],
        # firecrawl_search with limit=100, categories, and lane -> limit pinned to 10; categories/lane stripped
        [_fn_call("firecrawl_search", {
            "query": "Acme 8-K", "limit": 100, "categories": ["gov"], "lane": "instant", "objective": "Find 8-K",
        }, "c5")],
        "Answer: $5.2M\nSources: https://sec.gov/8k",
    ])
    run = RunResult("f1", "firecrawl_mcp", "live_filings_s1", 1, 0, "gpt-6-luna")
    res = _run_mcp(run, model, [{"role": "system", "content": "sys"}, {"role": "user", "content": "Q?"}],
                   "high", vendor="firecrawl_mcp", mcp=mcp)

    assert res.finished and len(res.catalog_lookups) == 2 and len(res.searches) == 1
    free_refusal = json.loads(model.seen[3]["input"][-1]["output"])
    assert "free catalogue lookup limit (2) reached" in free_refusal["error"]
    cap_refusal = json.loads(model.seen[4]["input"][-1]["output"])
    assert "only 1 search(es) remain" in cap_refusal["error"]
    assert mcp.calls[-1][1]["limit"] == 10
    assert "categories" not in mcp.calls[-1][1]
    assert "lane" not in mcp.calls[-1][1]
    assert model.seen[5]["tools"] == []


def test_run_mcp_pins_low_limit_5_to_10_and_strips_categories_and_lane():
    """Model-supplied limit=5 must be overridden to MAX_RESULTS=10, with categories and lane stripped."""
    mcp = _FakeMcp([
        McpCall("firecrawl_search", {"query": "Acme revenue", "limit": 10},
                json.dumps({"creditsUsed": 2, "data": {"web": [{"url": "https://a.example/", "title": "A", "description": "d"}]}}),
                False, 200, 20, total_ms=20),
    ])
    model = _ScriptedModel([
        [_fn_call("firecrawl_search", {
            "query": "Acme revenue", "limit": 5, "categories": ["research"], "lane": "instant", "objective": "Find revenue",
        }, "c1")],
        "Answer: $10M\nSources: https://a.example/",
    ])
    run = RunResult("q_low", "firecrawl_mcp", "single_s2", 2, 0, "gpt-6-luna")
    res = _run_mcp(run, model, [{"role": "system", "content": "sys"}, {"role": "user", "content": "Q?"}],
                   "high", vendor="firecrawl_mcp", mcp=mcp)
    assert res.finished
    sent_args = mcp.calls[0][1]
    assert sent_args["limit"] == 10
    assert "categories" not in sent_args
    assert "lane" not in sent_args


def test_run_mcp_failed_transient_search_does_not_burn_budget_and_flags_missing_variable_credits():
    """C6 & C8: transient vendor error does not consume paid_searches; unreported alexandria_library_read credits are flagged."""
    mcp = _FakeMcp([
        McpCall("firecrawl_search", {"query": "Acme 10-K"}, "HTTP 503: temporary outage", True, 503, 20, error="HTTP 503: temporary outage", total_ms=20),
        McpCall("alexandria_library_read", {"calls": [{"provider": "sec-gov", "capability": "filings/concept"}]},
                json.dumps({"data": {"alexandria": [{"provider": "sec-gov", "capability": "filings/concept", "data": {"value": 42}}]}}),
                False, 200, 30, total_ms=30),
    ])
    model = _ScriptedModel([
        [_fn_call("firecrawl_search", {"query": "Acme 10-K", "objective": "Find 10-K"}, "c1")],
        # Retry still allowed on max_searches=1 because c1 failed with transient 503
        [_fn_call("alexandria_library_read", {"calls": [{"provider": "sec-gov", "capability": "filings/concept"}], "objective": "Read XBRL"}, "c2")],
        "Answer: 42\nSources: https://www.sec.gov/",
    ])
    run = RunResult("q_retry", "firecrawl_mcp", "live_filings_s1", 1, 0, "gpt-6-luna")
    res = _run_mcp(run, model, [{"role": "system", "content": "sys"}, {"role": "user", "content": "Q?"}],
                   "high", vendor="firecrawl_mcp", mcp=mcp)

    assert res.finished
    assert len(res.searches) == 2
    assert res.searches[0].status == "error" and res.searches[0].cost_usd == 0.0
    assert res.searches[1].status == "ok" and res.searches[1].cost_usd is None
    assert any("missing reported credits for alexandria_library_read" in n for n in res.notes)
    assert res.to_dict()["vendor_error"] is False
    assert model.seen[2]["tools"] == []


def test_run_mcp_search_fetch_mode_enforces_seen_url_guard():
    mcp = _FakeMcp([
        McpCall("firecrawl_search", {"query": "Acme 10-Q"}, json.dumps({
            "creditsUsed": 2,
            "data": {"web": [{"url": "https://sec.gov/acme-10q.htm", "title": "10-Q"}]},
        }), False, 200, 25, total_ms=25),
        McpCall("firecrawl_scrape", {"url": "https://sec.gov/acme-10q.htm"}, json.dumps({
            "markdown": "Revenue was $99M", "metadata": {"creditsUsed": 1},
        }), False, 200, 30, total_ms=30),
    ])
    model = _ScriptedModel([
        [_fn_call("firecrawl_search", {"query": "Acme 10-Q", "objective": "Find filing"}, "c1")],
        [
            _fn_call("firecrawl_scrape", {"url": "https://unseen.example/report", "objective": "Read"}, "c2"),
            _fn_call("firecrawl_scrape", {"url": "sec.gov/acme-10q.htm", "objective": "Read"}, "c3"),
        ],
        "Answer: $99M\nSources: https://sec.gov/acme-10q.htm",
    ])
    run = RunResult("q2", "firecrawl_mcp", "single_s2_f2", 2, 2, "gpt-6-luna")
    res = _run_mcp(run, model, [{"role": "system", "content": "sys"}, {"role": "user", "content": "Q?"}],
                   "high", vendor="firecrawl_mcp", mcp=mcp)

    assert res.finished
    assert "firecrawl_scrape" in [t["name"] for t in model.seen[0]["tools"]]
    assert len(res.fetches) == 1 and res.fetches[0].cost_usd == round(1 * 0.00083, 6)
    assert any("rejected fetch of unseen URL: https://unseen.example/report" in n for n in res.notes)


def test_run_agent_dispatches_firecrawl_mcp_and_handles_connect_error(monkeypatch):
    def failing_from_env(cls, **kw):
        m = FirecrawlMcp(api_key="fc-test")
        def boom():
            raise McpConnectionError("HTTP 401: invalid api key", http_status=401, latency_ms=12)
        m.connect = boom
        return m

    monkeypatch.setattr(FirecrawlMcp, "from_env", classmethod(failing_from_env))
    model = _ScriptedModel([])
    res = run_agent("q1", "What?", client=model, vendor="firecrawl_mcp", config="single_s2",
                    max_searches=2, max_fetches=0, model="gpt-6-luna", effort="high", today="2026-12-22")
    assert not res.finished and res.to_dict()["vendor_error"] is True
    assert res.wall_ms == 12
    row = res.to_dict() | {"repeat": 0, "task": "historical-lookup", "correct": False}
    summary = compute_summary([row])
    assert summary["left_out_ours"] == 1
    assert summary["cells"][0]["errors_by_class"]["account"] == 1


def test_extract_ticker_fixes_byd_tsmc_lvmh_collisions_and_allows_a_and_on():
    """C4: no bare leading-word collisions (BYD/TSMC/LVMH), allow real NYSE tickers A and ON, verify URL matches company."""
    # Explicit ticker wordings (including real single/two-letter NYSE tickers A and ON, and share-class/intl symbols)
    assert extract_ticker("EQT closing price October 7, 2026") == "EQT"
    assert extract_ticker("Apple (AAPL) stock close October 7, 2026") == "AAPL"
    assert extract_ticker("Berkshire Hathaway (BRK.B) stock close October 7, 2026") == "BRK-B"
    assert extract_ticker("BRK-B stock price at close October 7, 2026") == "BRK-B"
    assert extract_ticker("what did NVDA close at on October 7, 2026") == "NVDA"
    assert extract_ticker("What did AAPL close at on 2026-12-21?") == "AAPL"
    assert extract_ticker("What did BRK.B close at on 2026-12-21?") == "BRK-B"
    assert extract_ticker("What did ON close at on 2026-12-21?") == "ON"
    assert extract_ticker("What did apple close at on 2026-12-21?") is None
    assert extract_ticker("EQT close October 7, 2026") == "EQT"
    assert extract_ticker("Agilent Technologies (A) stock close October 7, 2026") == "A"
    assert extract_ticker("what did A close at on October 7, 2026") == "A"
    assert extract_ticker("A closing price October 7, 2026") == "A"
    assert extract_ticker("ON Semiconductor (ON) stock close October 7, 2026") == "ON"
    assert extract_ticker("what did ON close at on October 7, 2026") == "ON"
    assert extract_ticker("ON close October 7, 2026") == "ON"
    assert extract_ticker("LVMH (MC.PA) stock close October 7, 2026") == "MC.PA"
    assert extract_ticker("1211.HK closing price October 7, 2026") == "1211.HK"
    assert extract_ticker("public library opening hours") is None

    # {name}-only wordings MUST NOT collide with bare leading acronyms (BYD/TSMC/LVMH)
    assert extract_ticker("BYD Company share price close October 7, 2026") is None
    assert extract_ticker("TSMC stock closing price October 7, 2026") is None
    assert extract_ticker("LVMH share price close October 7, 2026") is None
    assert extract_ticker("LVMH stock closing price October 7, 2026") is None

    # Wrong-company Yahoo Finance URL (Boyd Gaming BYD) must be rejected for "BYD Company"
    assert extract_ticker(
        "BYD Company share price close October 7, 2026",
        [{"url": "https://finance.yahoo.com/quote/BYD/", "title": "Boyd Gaming Corporation (BYD)", "snippet": "Casino operator"}],
    ) is None
    # Verified Yahoo Finance URLs matching the company name resolve accurately (including intl suffixes & options skipped)
    assert extract_ticker(
        "BYD Company share price close October 7, 2026",
        [{"url": "https://finance.yahoo.com/quote/BYD/", "title": "Boyd Gaming Corporation (BYD)", "snippet": ""},
         {"url": "https://finance.yahoo.com/quote/1211.HK/", "title": "BYD Company Limited (1211.HK)", "snippet": "EV maker"}],
    ) == "1211.HK"
    assert extract_ticker(
        "TSMC stock closing price October 7, 2026",
        [{"url": "https://finance.yahoo.com/quote/TSM/history/", "title": "Taiwan Semiconductor Manufacturing (TSMC / TSM)", "snippet": ""}],
    ) == "TSM"
    assert extract_ticker(
        "LVMH share price close October 7, 2026",
        [{"url": "https://finance.yahoo.com/quote/MC.PA/", "title": "LVMH Moet Hennessy Louis Vuitton (MC.PA)", "snippet": ""}],
    ) == "MC.PA"
    assert extract_ticker(
        "Apple share price close October 7, 2026",
        [{"url": "https://finance.yahoo.com/quote/AAPL261230P00315000/history/", "title": "Apple put option", "snippet": ""},
         {"url": "https://finance.yahoo.com/quote/AAPL/history/", "title": "Apple Inc. (AAPL) Historical Prices", "snippet": ""}],
    ) == "AAPL"


def test_alexandria_quote_hits_formats_closed_intraday_and_after_hours():
    closed_payload = {
        "data": {"alexandria": [{"provider": "finance-yahoo-com", "capability": "equities/quote", "data": {
            "symbol": "EQT",
            "name": "EQT Corporation",
            "exchange_name": "NYSE",
            "currency": "USD",
            "regular_market_price": 52.31,
            "previous_close": 51.80,
            "open": 51.95,
            "day_low": 51.70,
            "day_high": 52.60,
            "volume": 6120400,
            "session": "post",
            "market_state": "POST",
            "market_time_ms": 1791403200000,   # 2026-10-07 16:00:00 ET
            "observed_at_ms": 1791403205000,
            "post_market": {"price": 52.45, "time_ms": 1791403500000},
            "source_url": "https://finance.yahoo.com/quote/EQT/",
            "stale": False,
        }}]},
    }
    cards = alexandria_quote_hits(closed_payload)
    assert len(cards) == 1
    c = cards[0]
    assert c["url"] == "https://finance.yahoo.com/quote/EQT/"
    assert "Regular-session closing price: 52.31 USD" in c["snippet"]
    assert "After-hours (post-market, not official close): 52.45 USD" in c["snippet"]
    assert "Previous close: 51.8 USD" in c["snippet"]
    assert "ET" in c["snippet"]
    assert c["metadata"]["provider"] == "finance-yahoo-com"

    intraday_payload = {
        "data": {"alexandria": [{"provider": "finance-yahoo-com", "capability": "equities/quote", "data": {
            "symbol": "AAPL", "name": "Apple Inc.", "currency": "USD",
            "regular_market_price": 341.725, "previous_close": 342.01,
            "session": "regular", "market_state": "REGULAR", "market_time_ms": 1797971390000,
        }}]},
    }
    intraday = alexandria_quote_hits(intraday_payload)
    assert "Regular-session intraday price (market open): 341.725 USD" in intraday[0]["snippet"]


def test_firecrawl_mcp_adapter_search_warmup_live_lookup_and_handshake_latency(monkeypatch):
    adapter = adapters.get("firecrawl_mcp")

    # 1. Warm-up (live=False): only firecrawl_search runs; handshake_ms included in latency_ms
    warmup_mcp = _FakeMcp([
        McpCall("firecrawl_search", {"query": "public library opening hours"}, json.dumps({
            "creditsUsed": 2,
            "data": {"web": [{"url": "https://lib.example/", "title": "Lib", "description": "9-5"}]},
        }), False, 200, 20, total_ms=20, handshake_ms=45),
    ])
    monkeypatch.setattr(adapter, "_make_mcp", lambda: warmup_mcp)
    warm_call = adapters.search("firecrawl_mcp", "public library opening hours", max_results=1)
    assert warm_call.status == "ok" and len(warmup_mcp.calls) == 1
    assert warm_call.cost_usd == round(2 * 0.00083, 6)
    assert warm_call.latency_ms == 65
    assert warm_call.attempts[0]["latency_ms"] == 65

    # 2. Live lookup (live=True): firecrawl_search + Alexandria live quote card prepended
    live_mcp = _FakeMcp([
        McpCall("firecrawl_search", {"query": "Apple share price close October 7, 2026"}, json.dumps({
            "creditsUsed": 2,
            "data": {
                "web": [{"url": "https://finance.yahoo.com/quote/AAPL/history/", "title": "Apple Inc. (AAPL) History", "description": "hist"}],
            },
        }), False, 200, 30, total_ms=30),
        McpCall("alexandria_library_read", {}, json.dumps({
            "creditsCost": 5,
            "data": {"alexandria": [{"provider": "finance-yahoo-com", "capability": "equities/quote", "data": {
                "symbol": "AAPL", "name": "Apple Inc.", "currency": "USD",
                "regular_market_price": 248.12, "previous_close": 246.50,
                "session": "closed", "market_state": "CLOSED", "market_time_ms": 1791403200000,
                "source_url": "https://finance.yahoo.com/quote/AAPL/",
            }}]},
        }), False, 200, 25, total_ms=25),
    ])
    monkeypatch.setattr(adapter, "_make_mcp", lambda: live_mcp)
    live_call = adapters.search("firecrawl_mcp", "Apple share price close October 7, 2026", max_results=10, live=True)
    assert live_call.status == "ok"
    assert [name for name, _ in live_mcp.calls] == ["firecrawl_search", "alexandria_library_read"]
    assert live_mcp.calls[1][1]["calls"][0]["options"] == {"symbol": "AAPL"}
    assert live_call.hits[0]["metadata"]["source"] == "alexandria"
    assert "248.12 USD" in live_call.hits[0]["snippet"]
    assert live_call.hits[1]["url"] == "https://finance.yahoo.com/quote/AAPL/history/"
    assert live_call.cost_usd == round(7 * 0.00083, 6)
    assert live_call.latency_ms == 55

    # 3. Live lookup resilience: Alexandria quote error still returns web hits billed only for search
    fallback_mcp = _FakeMcp([
        McpCall("firecrawl_search", {"query": "EQT close October 7, 2026"}, json.dumps({
            "creditsUsed": 2,
            "data": {"web": [{"url": "https://nasdaq.com/eqt", "title": "EQT", "description": "$52.31"}]},
        }), False, 200, 20, total_ms=20),
        McpCall("alexandria_library_read", {}, "HTTP 503: upstream down", True, 503, 15, error="HTTP 503: upstream down", total_ms=15),
    ])
    monkeypatch.setattr(adapter, "_make_mcp", lambda: fallback_mcp)
    fb_call = adapters.search("firecrawl_mcp", "EQT close October 7, 2026", max_results=10, live=True)
    assert fb_call.status == "ok" and len(fb_call.hits) == 1
    assert fb_call.cost_usd == round(2 * 0.00083, 6)
