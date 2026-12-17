"""Offline contract tests for every tool setup in tools/*.yaml.

No API keys and no network: requests and replies are scripted. Each setup must normalize replies into hits with a
url, title, snippet and publication date when the API returns one, handle empty replies, and turn timeouts and
rate-limit errors into an error VendorCall instead of crashing a benchmark run.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import requests
import yaml

from harness import adapters, search_api

TOOLS_DIR = Path(adapters.TOOLS_DIR)
DAY = "2026-07-28"

# The publication-date field each API returns (its value is the day above; Tavily uses an RFC 2822 date).
DATE_FIELDS = {
    "brave": ("page_age", DAY),
    "exa": ("publishedDate", DAY),
    "firecrawl": ("date", DAY),
    "keenable": ("published_at", DAY),
    "nimble": ("date", DAY),
    "parallel": ("publish_date", DAY),
    "perplexity": ("date", DAY),
    "serp": ("date", DAY),
    "tako": ("publish_date", DAY),
    "tavily": ("published_date", "Tue, 28 Jul 2026 12:00:00 GMT"),
    "tinyfish": ("date", DAY),
    "you": ("page_age", DAY),
}


def _specs():
    for path in sorted(TOOLS_DIR.glob("*.yaml")):
        spec = yaml.safe_load(path.read_text())
        for key in spec["setups"]:
            yield path.stem, key


SETUPS = [pytest.param(tool, key, id=f"{tool}:{key}") for tool, key in _specs()]


def _hit(tool: str, i: int, *, dated: bool) -> dict:
    item = {"url": f"https://example.com/filing-{i}", "title": f"Filing {i}", "description": "revenue rose",
            "snippet": "revenue rose", "content": "revenue rose", "excerpts": ["revenue rose"],
            "highlights": ["revenue rose"]}
    if dated:
        field, value = DATE_FIELDS[tool]
        item[field] = value
    return item


def _payload(tool: str, *, dated: bool = True, count: int = 1) -> dict:
    """A minimal reply in this API's own shape with `count` unique hits."""
    items = [_hit(tool, i, dated=dated) for i in range(count)]
    if tool == "brave":
        return {"web": {"results": items}}
    if tool == "firecrawl":
        return {"data": {"web": items}}
    if tool == "keenable":
        return {"results": items, "usage": {"credits": count}}
    if tool == "tako":
        return {"web_results": items}
    if tool == "you":
        return {"results": {"web": items}}
    return {"results": items}


def _allow_env(monkeypatch, key: str) -> None:
    for name in adapters.get(key).env_keys:
        monkeypatch.setenv(name, "test")


def _script_ok(monkeypatch, payload: dict) -> list:
    sent = []

    def fake_send(req, **_):
        sent.append(req)
        return search_api.VendorCall("ok", 5, {"url": req.url}, payload, None,
                                     [{"attempt": 1, "status_code": 200, "latency_ms": 5}])

    monkeypatch.setattr(search_api, "send", fake_send)
    return sent


class _Reply:
    def __init__(self, status_code: int):
        self.status_code = status_code
        self.ok = status_code < 400
        self.text = '{"error": "rate limited"}'

    def json(self) -> dict:
        return {"error": "rate limited"}


def test_every_tool_yaml_maps_to_a_registered_adapter():
    specs = {p.stem: yaml.safe_load(p.read_text()) for p in sorted(TOOLS_DIR.glob("*.yaml"))}
    assert specs
    assert set(specs) == set(adapters.ADAPTERS)
    setup_keys = []
    for stem, spec in specs.items():
        assert spec["tool"] == stem
        assert spec["setups"], stem
        setup_keys.extend(spec["setups"])
    assert len(set(setup_keys)) == len(setup_keys)
    assert set(setup_keys) == set(adapters.BOARD_VENDORS)
    assert set(setup_keys) <= set(adapters.REGISTRY)


@pytest.mark.parametrize("tool,key", SETUPS)
def test_search_normalizes_hits_to_url_title_snippet_and_date(tool, key, monkeypatch):
    _allow_env(monkeypatch, key)
    sent = _script_ok(monkeypatch, _payload(tool, dated=True, count=2))
    call = adapters.search(key, "revenue 2026", max_results=10)
    assert call.status == "ok" and call.error is None
    assert len(sent) == 1 and sent[0].url.startswith("https://")
    assert len(call.hits) == 2
    for hit in call.hits:
        assert {"url", "title", "snippet"} <= hit.keys()
        assert all(isinstance(hit[f], str) for f in ("url", "title", "snippet"))
        assert hit["url"].startswith("https://example.com/filing-")
        assert hit["snippet"] == "revenue rose"
        assert hit["published"] == DAY
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", hit["published"])
    _script_ok(monkeypatch, _payload(tool, dated=True, count=3))
    capped = adapters.search(key, "revenue 2026", max_results=2)
    assert len(capped.hits) == 2


@pytest.mark.parametrize("tool,key", SETUPS)
def test_search_empty_results_are_ok(tool, key, monkeypatch):
    _allow_env(monkeypatch, key)
    _script_ok(monkeypatch, {})
    call = adapters.search(key, "no matches")
    assert call.status == "ok" and call.error is None
    assert call.hits == []


@pytest.mark.parametrize("tool,key", SETUPS)
def test_search_missing_publication_date_is_not_invented(tool, key, monkeypatch):
    _allow_env(monkeypatch, key)
    _script_ok(monkeypatch, _payload(tool, dated=False, count=1))
    hits = adapters.search(key, "revenue 2026").hits
    assert len(hits) == 1
    assert "published" not in hits[0]


@pytest.mark.parametrize("tool,key", SETUPS)
def test_search_timeout_and_rate_limit_return_error_call(tool, key, monkeypatch):
    _allow_env(monkeypatch, key)
    real_send = search_api.send
    calls = []
    behaviour = {"raise": True, "status": 429}

    def fake_request(**kwargs):
        calls.append(kwargs)
        if behaviour["raise"]:
            raise requests.Timeout("read timed out")
        return _Reply(behaviour["status"])

    def fast_send(req, **kwargs):
        return real_send(req, request_fn=fake_request, sleep_fn=lambda _s: None, **kwargs)

    monkeypatch.setattr(search_api, "send", fast_send)

    timed_out = adapters.search(key, "revenue 2026")
    assert timed_out.status == "error" and "Timeout" in timed_out.error
    assert timed_out.hits == [] and timed_out.cost_usd == 0.0
    assert len(timed_out.attempts) == 4 and len(calls) == 4     # one try plus three retries

    calls.clear()
    behaviour.update({"raise": False, "status": 429})
    limited = adapters.search(key, "revenue 2026")
    assert limited.status == "error" and limited.error.startswith("HTTP 429")
    assert limited.hits == [] and limited.cost_usd == 0.0
    assert len(limited.attempts) == 4 and len(calls) == 4
