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


def test_epochal_live_search_entities_and_fetch(monkeypatch):
    """Epochal Live Search: query and num_results only (capped at 10), World entity data added to the snippet,
    and a page Epochal could not read (200 with status error) is a failed fetch. Dry: nothing reaches Epochal."""
    monkeypatch.setenv("EPOCHAL_API_KEY", "k")
    stock = {"id": "https://world.epochal.com/stock/x", "type": "stock", "updated_at": "2026-12-03T17:40:00Z",
             "properties": {"identifiers": {"ticker": "NVDA"}, "latest": {"date": "2026-12-02", "close": 151.72}}}
    results = [{"url": "https://world.epochal.com/stock/x", "title": "Nvidia Corp", "snippet": "NVDA", "entity": stock},
               {"url": "https://a.example/", "title": "A", "snippet": "s", "published_at": "2026-12-01T06:00:00Z",
                "entity": None},
               {"url": "https://a.example/", "title": "dup", "snippet": "d"}]
    sent = _scripted(monkeypatch, [_reply(200, {"request_id": "r", "results": results}),
                                   _reply(200, {"status": "success", "url": "https://a.example/",
                                                "final_url": "https://a.example/p", "title": "A", "content": "page"}),
                                   _reply(200, {"status": "error", "page_error": {"http_status_code": 404},
                                                "content": ""})])
    assert adapters.required_env(["epochal"]) == ["EPOCHAL_API_KEY"]
    call = adapters.search("epochal", "NVDA close", max_results=20)
    assert sent[0].url == "https://api.epochal.com/v1/search"
    assert sent[0].body == {"query": "NVDA close", "num_results": 10}
    assert call.cost_usd == 0.005 and [h["url"] for h in call.hits] == ["https://world.epochal.com/stock/x",
                                                                         "https://a.example/"]
    assert call.hits[0]["snippet"] == ('NVDA\nEpochal World stock data (updated 2026-12-03T17:40:00Z): '
                                       '{"identifiers":{"ticker":"NVDA"},"latest":{"date":"2026-12-02","close":151.72}}')
    assert call.hits[0]["metadata"]["entity_type"] == "stock"
    assert call.hits[1]["snippet"] == "s" and call.hits[1]["published"] == "2026-12-01"
    page = adapters.fetch("epochal", "https://a.example/", objective="o", max_chars=100)
    assert sent[1].body == {"url": "https://a.example/", "max_characters": 100}
    assert page.page["text"] == "page" and page.page["final_url"] == "https://a.example/p"
    assert adapters.fetch("epochal", "https://a.example/", objective="o", max_chars=100).status == "error"


def test_jevlin_fast_presets(monkeypatch):
    assert {"jevlin_fast_economy", "jevlin_fast_standard"} <= set(adapters.BOARD_VENDORS)
    assert adapters.required_env(["jevlin_fast_economy"]) == ["JEVLIN_API_KEY"]
    monkeypatch.setenv("JEVLIN_API_KEY", "k")
    monkeypatch.delenv("JEVLIN_BASE_URL", raising=False)
    merged = {"merged": [
        {"url": "https://a.example/10-q", "title": "A", "excerpt": "CET1 was 11.7%", "published": "2026-07-28T00:00:00Z",
         "found_by": [{"provider": "exa-lite", "rank": 1}, {"provider": "serper", "rank": 3}]},
        {"url": "https://a.example/10-q", "title": "A again", "excerpt": "dup"},
        {"url": "https://b.example/", "title": "B", "excerpt": "y", "found_by": [{"provider": "parallel-fast", "rank": 2}]}],
        "usage": {"cost_micros": 5300}}
    sent = _scripted(monkeypatch, [_reply(200, merged), _reply(200, {"merged": []}), _reply(200, {"merged": []})])
    call = adapters.search("jevlin_fast_standard", "Trustmark CET1 2Q26")
    assert sent[0].url == "https://api.jevlin.ai/v1/search" and sent[0].headers["Authorization"] == "Bearer k"
    assert sent[0].body == {"query": "Trustmark CET1 2Q26", "tier": "fast", "fast_set": "standard", "view": "merged",
                            "max_results": 10, "merged_limit": 10, "page_chars": 4000, "cache": "refresh"}
    assert [h["url"] for h in call.hits] == ["https://a.example/10-q", "https://b.example/"]
    assert call.hits[0]["snippet"] == "CET1 was 11.7%" and call.hits[0]["published"] == "2026-07-28"
    assert call.hits[0]["metadata"]["found_by"] == ["exa-lite", "serper"] and "published" not in call.hits[1]
    assert call.cost_usd == 0.0053
    assert adapters.search("jevlin_fast_economy", "q").cost_usd == 0.0013 and sent[1].body["fast_set"] == "economy"
    adapters.search("jevlin_fast_economy", "site:www.sec.gov/Archives Trustmark 10-Q", objective="Find the CET1 ratio")
    assert sent[2].body["query"] == "Trustmark 10-Q" and sent[2].body["domain_filter"] == ["sec.gov"]
    assert sent[2].body["objective"] == "Find the CET1 ratio"
    monkeypatch.setenv("JEVLIN_BASE_URL", "https://router.example/")
    assert adapters.get("jevlin_fast_standard").search_request("q", 10).url == "https://router.example/v1/search"
