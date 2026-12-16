"""Request and response contracts of individual adapters, and the publication dates added to hits."""
from harness import adapters, live_collect, search_api
from harness.adapters.parallel import site_filters


def _reply(status, payload):
    return search_api.VendorCall("ok" if status < 400 else "error", 5, {"url": "x"}, payload,
                                 None if status < 400 else f"HTTP {status}: {payload}",
                                 [{"attempt": 1, "status_code": status, "latency_ms": 5}])


def _scripted(monkeypatch, replies):
    sent = []

    def fake_send(req, **_):
        sent.append(req)
        return replies.pop(0)

    monkeypatch.setattr(search_api, "send", fake_send)
    monkeypatch.setattr(search_api, "assert_public_url", lambda url: None)
    return sent


def test_site_filters_become_include_domains():
    assert site_filters("site:sec.gov/Archives/edgar/data/1 10-Q") == ("10-Q", ["sec.gov/Archives/edgar/data/1"])
    assert site_filters("(site:ecb.europa.eu OR site:federalreserve.gov) EUR USD rate") == (
        "EUR USD rate", ["ecb.europa.eu", "federalreserve.gov"])
    assert site_filters("site:https://www.Investor.ResMed.com/news/ GLP-1") == ("GLP-1", ["investor.resmed.com/news"])
    assert site_filters("site:sec.gov/Archives 10-Q", paths=False) == ("10-Q", ["sec.gov"])
    assert site_filters("Boeing backlog Q2 2026") == ("Boeing backlog Q2 2026", [])


def test_parallel_sends_objective_and_keyword_query(monkeypatch):
    monkeypatch.setenv("PARALLEL_API_KEY", "k")
    sent = _scripted(monkeypatch, [_reply(200, {"results": []}), _reply(200, {"results": []})])
    adapters.search("parallel_advanced", "Trustmark CET1 2Q26 site:investors.trustmark.com/news",
                    objective="Find Trustmark's CET1 ratio at 30 June 2026.")
    assert sent[0].body == {"objective": "Find Trustmark's CET1 ratio at 30 June 2026.",
                            "search_queries": ["Trustmark CET1 2Q26"], "mode": "advanced",
                            "advanced_settings": {"max_results": 10,
                                                  "source_policy": {"include_domains": ["investors.trustmark.com/news"]}}}
    adapters.search("parallel_fast", "Boeing backlog Q2 2026")       # no objective: the query stands in for it
    assert sent[1].body["objective"] == "Boeing backlog Q2 2026" and "source_policy" not in sent[1].body["advanced_settings"]


def test_publication_dates_are_added_to_hits(monkeypatch):
    monkeypatch.setenv("PARALLEL_API_KEY", "k")
    _scripted(monkeypatch, [_reply(200, {"results": [
        {"url": "https://a.example/", "title": "A", "excerpts": ["x"], "publish_date": "2026-07-28"},
        {"url": "https://b.example/", "title": "B", "excerpts": ["y"]}]})])
    hits = adapters.search("parallel_fast", "q").hits
    assert hits[0]["published"] == "2026-07-28" and "published" not in hits[1]
    assert search_api.result_dates({"results": [{"link": "https://c.example/", "timestamp": 1785222000}]}) == {
        "https://c.example/": "2026-07-28"}


def test_keenable_pro_and_realtime(monkeypatch):
    assert {"keenable_pro", "keenable_realtime"} <= set(adapters.BOARD_VENDORS)
    assert adapters.required_env(["keenable_pro"]) == ["KEENABLE_API_KEY"]
    assert live_collect.limit_for("keenable_pro") is live_collect.limit_for("keenable_realtime")
    monkeypatch.setenv("KEENABLE_API_KEY", "k")
    sent = _scripted(monkeypatch, [_reply(200, {"results": [{"url": "https://a.example/", "title": "A", "snippet": "s",
                                                             "published_at": "2026-10-07T00:00:00Z"}],
                                                "usage": {"credits": 2}}),
                                   _reply(200, {"results": []}),
                                   _reply(200, {"url": "https://a.example/", "title": "A", "content": "page"}),
                                   _reply(200, {"url": "https://a.example/", "content": ""})])
    call = adapters.search("keenable_pro", "q", max_results=80)
    assert sent[0].body == {"query": "q", "mode": "pro", "max_results": 50}
    assert call.cost_usd == 0.008 and call.hits[0]["published"] == "2026-10-07"
    assert adapters.search("keenable_realtime", "q").cost_usd == 0.004 and sent[1].body["mode"] == "realtime"
    page = adapters.fetch("keenable_pro", "https://a.example/", objective="o", max_chars=100)
    assert page.page["text"] == "page" and sent[2].params == {"url": "https://a.example/", "max_chars": 100, "live": "false"}
    assert adapters.fetch("keenable_pro", "https://a.example/", objective="o", max_chars=100).status == "error"


def test_firecrawl_sends_enrichment_and_passes_additional_results(monkeypatch):
    """Firecrawl setup agreed on 11 Dec 2026: enrichment on, no scrapeOptions, additionalResults handed to the agent.
    Dry: the HTTP call is scripted, nothing reaches Firecrawl."""
    monkeypatch.setenv("FIRECRAWL_API_KEY", "k")
    web = [{"url": f"https://w{i}.example/", "title": f"W{i}", "description": f"d{i}"} for i in range(3)]
    extra = [{"url": "https://w0.example/", "title": "dup of a web hit", "description": "x"},
             {"url": "https://x.example/", "title": "X", "description": "extra"},
             {"title": "No URL", "content": "CET1 13.07%"},
             {"title": "Only fields", "value": 42},
             "not a dict"]
    sent = _scripted(monkeypatch, [_reply(200, {"success": True, "data": {"web": web, "additionalResults": extra}}),
                                   _reply(200, {"success": True, "data": {"web": web}})])
    call = adapters.search("firecrawl", "First Financial Bank CET1 1Q26", max_results=2)
    assert sent[0].url == "https://api.firecrawl.dev/v2/search"
    assert sent[0].body == {"query": "First Financial Bank CET1 1Q26", "limit": 2, "enrichment": True}
    assert "scrapeOptions" not in sent[0].body
    urls = [h["url"] for h in call.hits]
    # additional results first, none dropped (the one sharing w0's URL stays), then web capped at limit
    assert urls[:4] == ["https://w0.example/", "https://x.example/", "firecrawl://additional-result/2",
                        "firecrawl://additional-result/3"]
    assert urls[4:] == ["https://w0.example/", "https://w1.example/"]
    assert all(h["metadata"] == {"source": "additionalResults"} for h in call.hits[:4])
    assert call.hits[0]["snippet"] == "x" and call.hits[4]["snippet"] == "d0"
    assert call.hits[2]["snippet"] == "CET1 13.07%" and call.hits[3]["snippet"] == '{"value": 42}'
    assert [h["url"] for h in adapters.search("firecrawl", "q", live=True).hits] == [
        "https://w0.example/", "https://w1.example/", "https://w2.example/"]   # live lookup: same request, no extras
    assert sent[1].body["enrichment"] is True


def test_firecrawl_without_enrichment_ignores_additional_results(monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API_KEY", "k")
    from harness.adapters.firecrawl import Firecrawl
    plain = Firecrawl()
    assert plain.search_request("q", 5).body == {"query": "q", "limit": 5}
    payload = {"data": {"web": [{"url": "https://a.example/"}], "additionalResults": [{"url": "https://b.example/"}]}}
    assert [h["url"] for h in plain.parse_hits(payload, 5)] == ["https://a.example/"]


def test_linkup_depths_and_fetch_modes(monkeypatch):
    """Linkup search depths and fetch modes.
    Dry: all HTTP calls are scripted; nothing reaches Linkup.
    """
    monkeypatch.setenv("LINKUP_API_KEY", "k")

    cases = [
        ("linkup_flash", "flash", "standard", 0.005, 0.001),
        ("linkup_fast", "fast", "standard", 0.005, 0.001),
        ("linkup_standard", "standard", "standard", 0.005, 0.001),
        ("linkup_deep", "deep", "standard", 0.050, 0.001),
        ("linkup_flash_pro_fetch", "flash", "pro", 0.005, 0.005),
        ("linkup_fast_pro_fetch", "fast", "pro", 0.005, 0.005),
        ("linkup_standard_pro_fetch", "standard", "pro", 0.005, 0.005),
        ("linkup_deep_pro_fetch", "deep", "pro", 0.050, 0.005),
    ]

    assert {case[0] for case in cases} <= set(adapters.BOARD_VENDORS)
    assert adapters.required_env(["linkup_fast"]) == ["LINKUP_API_KEY"]

    search_response = {
        "results": [
            {
                "name": "Apple Q4 Earnings",
                "url": "https://investor.apple.com/example",
                "content": "Apple reported quarterly revenue growth.",
                "publishedAt": "2026-10-29",
                "type": "text",
            }
        ]
    }

    fetch_response = {
        "markdown": "# Apple earnings\nRevenue increased.",
        "url": "https://investor.apple.com/example",
        "title": "Apple earnings",
    }

    replies = []
    for _ in cases:
        replies.extend([
            _reply(200, search_response),
            _reply(200, fetch_response),
        ])

    sent = _scripted(monkeypatch, replies)

    for setup, depth, fetch_mode, search_cost, fetch_cost in cases:

        # Search
        call = adapters.search(
            setup,
            "Apple quarterly revenue 2026",
            max_results=10,
        )

        assert call.status == "ok"
        assert call.cost_usd == search_cost
        assert call.hits[0]["title"] == "Apple Q4 Earnings"
        assert call.hits[0]["url"] == "https://investor.apple.com/example"
        assert call.hits[0]["published"] == "2026-10-29"

        assert sent[-1].method == "POST"
        assert sent[-1].url == "https://api.linkup.so/v1/search"
        assert sent[-1].body == {
            "q": "Apple quarterly revenue 2026",
            "depth": depth,
            "outputType": "searchResults",
            "maxResults": 10,
        }

        # Native fetch
        page = adapters.fetch(
            setup,
            "https://investor.apple.com/example",
            objective="Find quarterly revenue",
            max_chars=500,
        )

        assert page.status == "ok"
        assert page.cost_usd == fetch_cost
        assert page.page["text"] == fetch_response["markdown"]
        assert page.page["title"] == "Apple earnings"
        assert page.page["final_url"] == fetch_response["url"]

        assert sent[-1].method == "POST"
        assert sent[-1].url == "https://api.linkup.so/v1/fetch"
        assert sent[-1].body == {
            "url": "https://investor.apple.com/example",
            "extractImages": False,
            "includeRawContent": False,
            "renderJs": False,
            "mode": fetch_mode,
        }

    assert len(sent) == 16