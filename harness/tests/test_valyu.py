"""Offline Valyu web search tests."""

import pytest

from harness import adapters, cli, search_api


@pytest.fixture
def reply(monkeypatch):
    monkeypatch.setenv("VALYU_API_KEY", "dummy-valyu-key")

    def install(payload, status=200):
        class Response:
            status_code = status
            ok = status == 200

            def json(self):
                return payload

        sent = []

        def request(**kwargs):
            sent.append(kwargs)
            return Response()

        send = search_api.send
        monkeypatch.setattr(search_api, "send", lambda req: send(req, request_fn=request, retries=0))
        return sent

    return install


def test_registration_and_pricing_display(capsys):
    assert adapters.required_env(["valyu_web"]) == ["VALYU_API_KEY"]
    cli.cmd_vendors(None)
    line = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("valyu_web "))
    assert "variable pricing" in line


@pytest.mark.parametrize("live", [False, True])
def test_web_request(reply, live):
    sent = reply({"success": True, "results": []})
    query = "site:sec.gov 8-K earnings"
    call = adapters.search("valyu_web", query, max_results=7, live=live)
    assert call.status == "ok" and call.hits == [] and call.cost_usd == 0
    assert len(sent) == 1
    assert sent[0]["method"] == "POST"
    assert sent[0]["url"] == "https://api.valyu.ai/v1/search"
    assert sent[0]["headers"]["X-API-Key"] == "dummy-valyu-key"
    assert sent[0]["json"] == {"query": query, "search_type": "web", "max_num_results": 7}
    assert "dummy-valyu-key" not in str(call.raw_request)
    assert not adapters.get("valyu_web").native_fetch


def test_content_dates_and_cost_before_deduplication(reply):
    text = "a" * 15000
    rows = [
        {"url": "https://example.org/a", "title": "A", "content": text,
         "source": "web", "date": "2026-04-01", "publication_date": "2026-03-12T12:00:00Z"},
        {"url": "https://example.org/a", "content": "duplicate"},
        {"url": "https://example.org/b", "description": "fallback"},
    ]
    reply({"success": True, "total_deduction_dollars": 0, "results": rows,
           "results_by_source": {"web": 3, "proprietary": 0}})
    call = adapters.search("valyu_web", "earnings")
    first, second = call.hits
    assert first["snippet"] == text and first["published"] == "2026-03-12"
    assert second["snippet"] == "fallback" and "published" not in second
    assert call.cost_usd == pytest.approx(0.001875)


@pytest.mark.parametrize("payload", [
    {"success": False, "results": []},
    {"success": "true", "results": []},
    {"results": []},
    {"success": True, "results": {}},
    {"_raw": "bad"},
    {"success": True, "results": [None, {}, {"url": " "}]},
    {"success": True, "results": [{"url": "https://example.org"}], "results_by_source": {"proprietary": 1}},
    {"success": True, "results_by_source": {"web": 1},
     "results": [{"url": "https://example.org", "source": "valyu/valyu-arxiv"}]},
    {"success": True, "results": [{"url": "https://example.org"}]},
    {"success": True, "results": [{"url": "https://example.org"}, {}], "results_by_source": {"web": 1}},
    
])
def test_invalid_reply(reply, payload):
    reply(payload)
    call = adapters.search("valyu_web", "test")
    assert call.status == "error" and call.error and not call.hits and call.cost_usd == 0


@pytest.mark.parametrize("counts", [
    None, {}, {"web": 0}, {"web": 2}, {"web": -1}, {"web": True}, {"web": "1"},
    {"web": 1, "proprietary": 1}, {"web": 1, "proprietary": False},
])
def test_invalid_source_counts(reply, counts):
    reply({"success": True, "results": [{"url": "https://example.org", "source": "web"}],
           "results_by_source": counts})
    call = adapters.search("valyu_web", "earnings")
    assert call.status == "error" and not call.hits and call.cost_usd == 0


def test_later_duplicate_supplies_date_without_replacing_first_hit(reply):
    url = "https://example.org/report"
    rows = [
        {"url": url, "content": "first", "date": "2026-04-01"},
        {"url": url, "content": "duplicate", "publication_date": "2026-03-12"},
    ]
    reply({"success": True, "results": rows, "results_by_source": {"web": 2}})
    call = adapters.search("valyu_web", "earnings")
    assert call.status == "ok" and len(call.hits) == 1
    assert call.hits[0]["snippet"] == "first" and call.hits[0]["published"] == "2026-03-12"
    assert call.cost_usd == pytest.approx(0.00125)


def test_http_error(reply):
    reply({"error": "unauthorized"}, status=401)
    call = adapters.search("valyu_web", "test")
    assert call.status == "error" and "401" in call.error and call.cost_usd == 0


def test_missing_key(monkeypatch):
    monkeypatch.delenv("VALYU_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="VALYU_API_KEY"):
        adapters.search("valyu_web", "test")


def test_limit_and_malformed_rows():
    adapter = adapters.get("valyu_web")
    rows = [None, {}, {"url": "https://example.org/a"}, {"url": "https://example.org/b"}]
    assert [h["url"] for h in adapter.parse_hits({"results": rows}, 1)] == ["https://example.org/a"]


def test_default_result_budget(reply):
    rows = [{"url": f"https://example.org/{i}"} for i in range(10)]
    sent = reply({"success": True, "results": rows, "results_by_source": {"web": 10}})
    call = adapters.search("valyu_web", "earnings")
    assert sent[0]["json"]["max_num_results"] == len(call.hits) == 10
    assert call.cost_usd == pytest.approx(0.00625)

@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize("bad_row", [
    None,
    {},
    {"url": None},
    {"url": ""},
    {"url": "   "},
    {"url": None, "publication_date": "2026-12-01"},
    "invalid result",
])
def test_malformed_row_preserves_valid_hits_and_cost(reply, bad_row, live):
    rows = [
        {
            "url": f"https://example.org/{i}",
            "source": "web",
            "content": f"Financial result {i}",
        }
        for i in range(9)
    ]
    rows.append(bad_row)

    reply({
        "success": True,
        "results_by_source": {"web": 10, "proprietary": 0},
        "results": rows,
    })

    call = adapters.search("valyu_web", "earnings", live=live)

    assert call.status == "ok"
    assert len(call.hits) == 9
    assert call.cost_usd == pytest.approx(0.006250)
    assert len(call.raw_response["results"]) == 10


def test_all_unusable_rows_preserve_verified_cost(reply):
    reply({
        "success": True,
        "results_by_source": {"web": 2, "proprietary": 0},
        "results": [{"url": None}, {"url": ""}],
    })

    call = adapters.search("valyu_web", "earnings")

    assert call.status == "error"
    assert call.hits == []
    assert call.cost_usd == pytest.approx(0.001250)
