"""The search agent: the model calls web_search (and, in search_fetch mode, web_fetch) until it answers or its
budget runs out.

Only searches and fetches are budgeted; turns are capped only as a safety net. A fetch is allowed only for a URL
that appeared in an earlier search result, so the model can't skip search by recalling URLs. Reasoning items
are carried between turns (store=False plus encrypted reasoning), so the model keeps its plan.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from . import adapters
from .adapters.firecrawl import parse_alexandria_hits, parse_mcp_search_hits
from .config import FETCH_MAX_CHARS, MAX_RESULTS, SAFETY_MAX_TURNS
from .firecrawl_mcp import (
    MCP_RESULT_CHARS,
    FirecrawlMcp,
    McpConnectionError,
    extract_mcp_credits_detail,
    urls_in,
)
from .live_collect import error_class
from .search_api import VendorCall

SYSTEM_PROMPT = (Path(__file__).parent / "agent_prompt.txt").read_text().rstrip("\n")

# Model baselines, shown under the board: they say how much a search API adds over the model alone and over the
# model's own search. Neither is a search API (harness/adapters has no entry for them).
#   no_search          the same agent and model with no search and no fetch: the model answers from what it knows.
#   openai_web_search  the same model, prompt and search budget with OpenAI's own web_search tool in place of a search
#                      API. The model writes its own queries and OpenAI runs them inside one Responses call
#                      (max_tool_calls = the class budget), so there is no per-search latency. Needs the OpenAI API
#                      itself (api.openai.com): an OpenAI-compatible endpoint may not run web_search on the live web.
#                      Cost: $10 per 1,000 web_search calls plus the tokens, the search content included
#                      (https://developers.openai.com/api/docs/pricing, 2026-12-01).
NO_SEARCH = "no_search"
OPENAI_WEB_SEARCH = "openai_web_search"
BASELINES = (NO_SEARCH, OPENAI_WEB_SEARCH)
NATIVE_USD_PER_SEARCH = 10 / 1000
NO_SEARCH_PROMPT = """Today's date is {today}.

You are a financial research assistant. No search or page tools are available in this run: answer from what you already know.

When you have the answer, reply with:
Answer: <the direct answer, with every figure, unit and date the question asks for>
Sources: <the sources you would cite, or "none">

Give one value for each part the question asks for.
Answer for the exact entity, period and measure asked.
Give figures at the precision you know them; don't round them.

Give your best answer for every part; if you are unsure of a figure, say so."""

WEB_SEARCH_TOOL = {
    "type": "function",
    "name": "web_search",
    "description": "Search the web. Returns up to 10 web results with url, title, snippet and the publication date when the provider gives one, plus any data records the search provider adds.",
    "parameters": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "The search query."}},
        "required": ["query"],
        "additionalProperties": False,
    },
    "strict": True,
}

# For search APIs that take a research objective with a keyword query (Adapter.objective_search): the model writes
# both. Field descriptions follow the API's own documentation.
OBJECTIVE_SEARCH_TOOL = {
    "type": "function",
    "name": "web_search",
    "description": WEB_SEARCH_TOOL["description"],
    "parameters": {
        "type": "object",
        "properties": {
            "objective": {"type": "string", "description": (
                "Natural-language description of the underlying question or goal driving the search. Used together "
                "with search_queries to focus results on the most relevant content. Should be self-contained with "
                "enough context to understand the intent of the search.")},
            "search_query": {"type": "string", "description": (
                "Concise keyword search query, 3-6 words each. Only one query is required. Used together with "
                "objective to focus results on the most relevant content.")},
        },
        "required": ["objective", "search_query"],
        "additionalProperties": False,
    },
    "strict": True,
}

WEB_FETCH_TOOL = {
    "type": "function",
    "name": "web_fetch",
    "description": (
        "Fetch the text of a page that appeared in an earlier search result. "
        "Use it when the snippet doesn't contain the figure you need."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "A URL from an earlier search result."},
            "objective": {"type": "string", "description": "What you need from the page."},
        },
        "required": ["url", "objective"],
        "additionalProperties": False,
    },
    "strict": True,
}


@dataclass
class SearchRecord:
    seq: int
    query: str
    status: str
    latency_ms: int
    cost_usd: float | None
    hits: list[dict[str, Any]]
    error: str | None
    raw_response: Any = None
    total_ms: int = 0         # latency_ms plus failed attempts and retry backoff
    attempts: int = 1
    objective: str = ""       # objective search APIs only: the objective the model wrote; query is its search_query
    raw_request: Any = None   # what was sent to the search API (method, url, body, params; keys redacted)
    connect_ms: int = 0       # our connection setup (DNS, TCP, TLS) on the attempt that returned; not in latency_ms


@dataclass
class FetchRecord:
    seq: int
    url: str
    objective: str
    status: str
    latency_ms: int
    cost_usd: float | None
    final_url: str = ""
    title: str = ""
    text: str = ""
    truncated: bool = False
    error: str | None = None
    raw_response: Any = None
    total_ms: int = 0
    attempts: int = 1


@dataclass
class RunResult:
    question_id: str
    vendor: str
    config: str
    max_searches: int
    max_fetches: int
    model: str
    answer: str = ""
    finished: bool = False
    notes: list[str] = field(default_factory=list)
    searches: list[SearchRecord] = field(default_factory=list)
    fetches: list[FetchRecord] = field(default_factory=list)
    catalog_lookups: list[dict[str, Any]] = field(default_factory=list)
    turns: int = 0
    llm_ms: int = 0           # model time, without our rate-limit backoff
    model_wait_ms: int = 0    # rate-limit backoff on the model (ours, not the search API's)
    wall_ms: int = 0          # total agent time without overhead: model time plus, per turn, the slowest search or fetch
                              # (same-turn calls as if parallel); model and search retry waits, failed search attempts
                              # and our connection setup are left out
    elapsed_ms: int = 0       # clock time of the whole run, backoff and sequential calls included
    turn_usage: list[dict[str, int]] = field(default_factory=list)
    turn_llm_ms: list[int] = field(default_factory=list)   # model time per turn, without rate-limit backoff
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cached_input_tokens: int = 0
    served_model: list[str] = field(default_factory=list)   # every distinct `model` the model API replied with

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["n_searches"] = len(self.searches)
        d["n_fetches"] = len(self.fetches)
        d["vendor_cost_usd"] = round(
            sum(s.cost_usd or 0 for s in self.searches) + sum(f.cost_usd or 0 for f in self.fetches), 6
        )
        d["search_ms"] = sum(s.latency_ms for s in self.searches)
        d["fetch_ms"] = sum(f.latency_ms for f in self.fetches)
        d["search_retry_ms"] = sum(s.total_ms - s.latency_ms for s in self.searches)   # neither includes setup
        d["search_connect_ms"] = sum(s.connect_ms for s in self.searches)
        d["vendor_error"] = bool(self.searches) and all(s.status != "ok" for s in self.searches)
        return d


def _get(item: Any, key: str, default: Any = None) -> Any:
    return item.get(key, default) if isinstance(item, dict) else getattr(item, key, default)


def _as_input(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return item
    if hasattr(item, "model_dump"):   # SDK object: keep every field (reasoning items need encrypted_content)
        return item.model_dump(exclude_none=True)
    return {k: v for k, v in {
        "type": _get(item, "type"),
        "id": _get(item, "id"),
        "call_id": _get(item, "call_id"),
        "name": _get(item, "name"),
        "arguments": _get(item, "arguments"),
    }.items() if v is not None}


def _tool_output(call: Any, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function_call_output",
        "call_id": _get(call, "call_id") or _get(call, "id"),
        "output": json.dumps(payload, ensure_ascii=False),
    }


def _args(call: Any) -> dict[str, Any]:
    raw = _get(call, "arguments", "")
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}



RETRY_COUNTS: dict[int, int] = {}  # status code -> retries so far (read by the runner for live error counts)


def _timing(vc: Any) -> tuple[int, int, int, int]:
    """(latency of the attempt that returned, total including failed attempts and backoff, attempts made, connection
    setup on the attempt that returned). Neither latency includes connection setup (harness/search_api.py send)."""
    attempts = [a for a in (getattr(vc, "attempts", None) or []) if isinstance(a, dict) and a.get("latency_ms") is not None]
    if not attempts:
        return vc.latency_ms, vc.latency_ms, 1, 0
    return int(attempts[-1]["latency_ms"]), vc.latency_ms, len(attempts), int(attempts[-1].get("connect_ms") or 0)


# After its budget is spent the model sometimes writes tool calls out as text ("to=functions.web_search {...}")
# before its answer; the saved answer keeps only the part from its last "Answer:" on.
_TOOL_TEXT = re.compile(r"to=(functions\.|web\.|multi_tool_use\.|web_search)")


def _final_text(text: str) -> str:
    text = text.strip()
    if _TOOL_TEXT.search(text) and "Answer:" in text:
        return text[text.rfind("Answer:"):].strip()
    return text


def web_searches(row: dict[str, Any]) -> int:
    """Native search's web searches. The model also sends arithmetic through the search tool ("calculator: 13.75/20.11*100");
    those calls are kept in searches but are not web searches and don't count toward the budget."""
    return sum(1 for s in row.get("searches") or [] if not str(s.get("query") or "").lstrip().lower().startswith("calculator:"))


def over_search_budget(row: dict[str, Any]) -> bool:
    """Native search runs its searches inside OpenAI's call, so the budget can't be enforced call by call and the model
    sometimes runs one web search more. Recorded (over_budget on the row) and reported; the answer is graded as is."""
    return row.get("vendor") == OPENAI_WEB_SEARCH and web_searches(row) > (row.get("max_searches") or 0)


def _create_with_backoff(client: Any, max_wait_s: float = 600, wait: list[float] | None = None, **kwargs: Any) -> Any:
    """responses.create, retrying 429s and transient server errors with exponential backoff (up to ~10 min)."""
    delay, waited = 5.0, 0.0
    while True:
        try:
            return client.responses.create(**kwargs)
        except Exception as exc:  # noqa: BLE001
            status = getattr(exc, "status_code", None)
            if status not in (429, 500, 502, 503, 504) or waited >= max_wait_s:
                raise
            RETRY_COUNTS[status] = RETRY_COUNTS.get(status, 0) + 1
            time.sleep(delay)
            waited += delay
            if wait is not None:
                wait.append(delay)
            delay = min(delay * 2, 60.0)

def run_agent(
    question_id: str,
    question: str,
    *,
    client: Any,
    vendor: str,
    config: str,
    max_searches: int,
    max_fetches: int,
    model: str,
    today: str | None = None,
    effort: str,
) -> RunResult:
    """vendor: a search API key, or a model baseline (BASELINES)."""
    run = RunResult(question_id, vendor, config, max_searches, max_fetches, model)
    fetch_clause = f" and up to {max_fetches} web_fetch call(s)" if max_fetches else " (no page fetching)"
    if vendor == NO_SEARCH:
        system = NO_SEARCH_PROMPT.format(today=today or date.today().isoformat())
    else:
        system = SYSTEM_PROMPT.format(today=today or date.today().isoformat(), max_searches=max_searches, fetch_clause=fetch_clause)
    conversation: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    if vendor == OPENAI_WEB_SEARCH:
        return _run_native(run, client, conversation, effort)
    if vendor != NO_SEARCH and adapters.get(vendor).mcp_search:
        return _run_mcp(run, client, conversation, effort, vendor=vendor)
    if vendor == NO_SEARCH:
        tools = []
    else:
        search_tool = OBJECTIVE_SEARCH_TOOL if adapters.get(vendor).objective_search else WEB_SEARCH_TOOL
        tools = [search_tool] + ([WEB_FETCH_TOOL] if max_fetches else [])
    seen_urls: set[str] = set()
    started = time.perf_counter()

    for _turn in range(SAFETY_MAX_TURNS):
        budget_left = len(run.searches) < max_searches or len(run.fetches) < max_fetches
        t0 = time.perf_counter()
        waits: list[float] = []
        response = _create_with_backoff(
            client,
            wait=waits,
            model=model,
            reasoning={"effort": effort},
            tools=tools if budget_left else [],
            input=conversation,
            max_output_tokens=64_000,
            store=False,
            include=["reasoning.encrypted_content"],   # store=False: carry reasoning between turns ourselves
        )
        waited_ms = int(sum(waits) * 1000)
        run.llm_ms += int((time.perf_counter() - t0) * 1000) - waited_ms
        run.model_wait_ms += waited_ms
        turn_llm_ms = int((time.perf_counter() - t0) * 1000) - waited_ms
        run.turn_llm_ms.append(turn_llm_ms)
        run.turns += 1
        served = _get(response, "model")
        if served and served not in run.served_model:
            run.served_model.append(served)
        usage = _get(response, "usage")
        if usage is not None:
            run.input_tokens += int(_get(usage, "input_tokens", 0) or 0)
            run.output_tokens += int(_get(usage, "output_tokens", 0) or 0)
            details = _get(usage, "output_tokens_details")
            run.reasoning_tokens += int(_get(details, "reasoning_tokens", 0) or 0) if details is not None else 0
            in_details = _get(usage, "input_tokens_details")
            run.cached_input_tokens += int(_get(in_details, "cached_tokens", 0) or 0) if in_details is not None else 0
            run.turn_usage.append({
                "input": int(_get(usage, "input_tokens", 0) or 0),
                "cached_input": int(_get(in_details, "cached_tokens", 0) or 0) if in_details is not None else 0,
                "output": int(_get(usage, "output_tokens", 0) or 0),
                "reasoning": int(_get(details, "reasoning_tokens", 0) or 0) if details is not None else 0,
            })

        calls = [i for i in (_get(response, "output") or []) if _get(i, "type") == "function_call"]
        run.wall_ms += turn_llm_ms
        turn_tool_ms = 0
        if not calls:
            run.answer = _final_text(_get(response, "output_text") or "")
            run.finished = True
            break
        for item in _get(response, "output") or []:   # keep reasoning so the model doesn't lose its plan
            conversation.append(_as_input(item))
        for call in calls:
            name, args = _get(call, "name"), _args(call)
            if name == "web_search":
                if len(run.searches) >= max_searches:
                    conversation.append(_tool_output(call, {"error": "search budget exhausted; no more tool calls are possible. Write your final answer now, in the Answer / Sources format, with what you have"}))
                    continue
                query = str(args.get("search_query") or args.get("query") or "").strip()
                objective = str(args.get("objective") or "").strip()
                vc = adapters.search(vendor, query, max_results=MAX_RESULTS, objective=objective or None)
                hits = vc.hits or []
                latency, total, n_attempts, setup_ms = _timing(vc)
                turn_tool_ms = max(turn_tool_ms, latency)
                seen_urls.update(h["url"] for h in hits if str(h.get("url") or "").startswith(("http://", "https://")))
                run.searches.append(SearchRecord(
                    len(run.searches) + 1, query, vc.status, latency, vc.cost_usd, hits, vc.error, vc.raw_response,
                    total_ms=total, attempts=n_attempts, objective=objective, raw_request=vc.raw_request,
                    connect_ms=setup_ms,
                ))
                payload = {"results": [{"url": h["url"], "title": h["title"], "snippet": h["snippet"],
                                        **({"published": h["published"]} if h.get("published") else {})} for h in hits]}
                if vc.status != "ok":
                    payload = {"error": vc.error or vc.status, "results": []}
                conversation.append(_tool_output(call, payload))
            elif name == "web_fetch":
                url = str(args.get("url") or "").strip()
                objective = str(args.get("objective") or "")
                if len(run.fetches) >= max_fetches:
                    conversation.append(_tool_output(call, {"error": "fetch budget exhausted; no more tool calls are possible. Write your final answer now, in the Answer / Sources format, with what you have"}))
                    continue
                if url not in seen_urls:
                    run.notes.append(f"rejected fetch of unseen URL: {url}")
                    conversation.append(_tool_output(call, {"error": "you can only fetch URLs that appeared in earlier search results"}))
                    continue
                try:
                    vc = adapters.fetch(vendor, url, objective=objective, max_chars=FETCH_MAX_CHARS)
                except Exception as exc:  # noqa: BLE001 - recorded, the run continues
                    vc = VendorCall("error", 0, {"url": url}, None, f"{type(exc).__name__}: {exc}", [], 0.0)
                page = vc.page or {}
                latency, total, n_attempts, _setup = _timing(vc)
                turn_tool_ms = max(turn_tool_ms, latency)
                run.fetches.append(FetchRecord(
                    len(run.fetches) + 1, url, objective, vc.status, latency, vc.cost_usd,
                    page.get("final_url", ""), page.get("title", ""), page.get("text", ""),
                    bool(page.get("truncated")), vc.error, None, total_ms=total, attempts=n_attempts,
                ))
                payload = {"url": page.get("final_url", url), "title": page.get("title", ""), "text": page.get("text", "")}
                if vc.status != "ok":
                    payload = {"error": vc.error or vc.status}
                conversation.append(_tool_output(call, payload))
            else:
                conversation.append(_tool_output(call, {"error": f"unknown tool {name}"}))
        run.wall_ms += turn_tool_ms
    else:
        run.notes.append("hit the safety turn cap without a final answer")

    run.elapsed_ms = int((time.perf_counter() - started) * 1000)
    return run


def _run_native(run: RunResult, client: Any, conversation: list[dict[str, Any]], effort: str) -> RunResult:
    """One Responses call with OpenAI's hosted web_search, capped at the class's search budget."""
    started = time.perf_counter()
    waits: list[float] = []
    response = _create_with_backoff(
        client,
        wait=waits,
        model=run.model,
        reasoning={"effort": effort},
        tools=[{"type": "web_search"}],
        max_tool_calls=run.max_searches,
        parallel_tool_calls=False,   # with parallel calls the model can go past max_tool_calls
        input=conversation,
        max_output_tokens=64_000,
        store=False,
        include=["web_search_call.action.sources"],
    )
    waited_ms = int(sum(waits) * 1000)
    llm_ms = int((time.perf_counter() - started) * 1000) - waited_ms
    run.llm_ms, run.model_wait_ms, run.wall_ms, run.turns = llm_ms, waited_ms, llm_ms, 1
    run.turn_llm_ms.append(llm_ms)
    if served := _get(response, "model"):
        run.served_model.append(served)
    usage = _get(response, "usage")
    if usage is not None:
        details, in_details = _get(usage, "output_tokens_details"), _get(usage, "input_tokens_details")
        run.input_tokens = int(_get(usage, "input_tokens", 0) or 0)
        run.output_tokens = int(_get(usage, "output_tokens", 0) or 0)
        run.reasoning_tokens = int(_get(details, "reasoning_tokens", 0) or 0) if details is not None else 0
        run.cached_input_tokens = int(_get(in_details, "cached_tokens", 0) or 0) if in_details is not None else 0
        run.turn_usage.append({"input": run.input_tokens, "cached_input": run.cached_input_tokens,
                               "output": run.output_tokens, "reasoning": run.reasoning_tokens})
    for item in _get(response, "output") or []:
        if _get(item, "type") != "web_search_call":
            continue
        action = _get(item, "action") or {}
        kind = _get(action, "type") or "search"
        if kind != "search":   # open_page / find_in_page: counted in the tool cap, recorded, not billed as a search
            run.notes.append(f"native {kind}: {_get(action, 'url') or ''}".strip())
            continue
        sources = [{"url": _get(x, "url"), "title": _get(x, "title") or "", "snippet": ""}
                   for x in (_get(action, "sources") or []) if str(_get(x, "url") or "").startswith("http")]
        ok = _get(item, "status") in (None, "completed")
        run.searches.append(SearchRecord(
            len(run.searches) + 1, str(_get(action, "query") or ""), "ok" if ok else str(_get(item, "status")),
            0, NATIVE_USD_PER_SEARCH, sources, None if ok else f"web_search_call {_get(item, 'status')}"))
    run.answer = _final_text(_get(response, "output_text") or "")
    run.finished = bool(run.answer)
    if not run.finished:
        run.notes.append(f"no final answer (status {_get(response, 'status')})")
    run.elapsed_ms = int((time.perf_counter() - started) * 1000)
    return run


def _record_usage(run: RunResult, response: Any) -> None:
    served = _get(response, "model")
    if served and served not in run.served_model:
        run.served_model.append(served)
    usage = _get(response, "usage")
    if usage is None:
        return
    run.input_tokens += int(_get(usage, "input_tokens", 0) or 0)
    run.output_tokens += int(_get(usage, "output_tokens", 0) or 0)
    details = _get(usage, "output_tokens_details")
    run.reasoning_tokens += int(_get(details, "reasoning_tokens", 0) or 0) if details is not None else 0
    in_details = _get(usage, "input_tokens_details")
    run.cached_input_tokens += int(_get(in_details, "cached_tokens", 0) or 0) if in_details is not None else 0
    run.turn_usage.append({
        "input": int(_get(usage, "input_tokens", 0) or 0),
        "cached_input": int(_get(in_details, "cached_tokens", 0) or 0) if in_details is not None else 0,
        "output": int(_get(usage, "output_tokens", 0) or 0),
        "reasoning": int(_get(details, "reasoning_tokens", 0) or 0) if details is not None else 0,
    })


def _mcp_query_label(name: str, args: dict[str, Any]) -> str:
    if name == "firecrawl_search":
        return str(args.get("query") or "").strip()
    if name == "alexandria_library_read":
        raw_calls = args.get("calls")
        if isinstance(raw_calls, list) and raw_calls:
            parts = [f"{c.get('provider', '')}/{c.get('capability', '')}" for c in raw_calls if isinstance(c, dict)]
            if parts:
                return f"{name}: {', '.join(parts)}"[:240]
    return f"{name}: {json.dumps(args, ensure_ascii=False)[:200]}"


def _normalize_search_args(
    args: dict[str, Any],
    *,
    max_results: int = MAX_RESULTS,
    allow_fetch: bool = False,
) -> dict[str, Any]:
    """Pin `firecrawl_search` to `max_results` (10) and drop `categories`/`lane` (and `scrapeOptions` when page
    fetching is off) for full recall parity with REST `/v2/search`."""
    out = dict(args)
    out["limit"] = max_results
    out.pop("categories", None)
    out.pop("lane", None)
    if not allow_fetch:
        out.pop("scrapeOptions", None)
    return out


def _run_mcp(
    run: RunResult,
    client: Any,
    conversation: list[dict[str, Any]],
    effort: str,
    *,
    vendor: str,
    mcp: Any = None,
) -> RunResult:
    """Hosted MCP tool loop (Firecrawl Scout + Alexandria): same model, effort, prompt, output format, and search/fetch
    budgets over Firecrawl's hosted MCP tools.

    Free catalogue lookups (`alexandria_library_search`) do not consume the paid search budget and may be batched in
    the same turn alongside paid calls (capped at `max(2, max_searches)`). Each successful `firecrawl_search` call
    (with `limit` defaulted and clamped to `MAX_RESULTS`) and each capability entry in a successful
    `alexandria_library_read.calls` counts as one search against `run.max_searches`; transient failed calls do not
    consume paid search budget. When page fetching is disabled (`max_fetches == 0`), `firecrawl_scrape` is omitted and
    `scrapeOptions` is stripped from `firecrawl_search`. Shared initialized MCP sessions avoid per-question handshake
    storms, and any actual handshake latency is included honestly in `wall_ms` and `search_ms`.
    """
    adapter = adapters.get(vendor)
    allow_fetch = adapter.native_fetch and run.max_fetches > 0
    credit_usd = float(getattr(adapter, "usd_per_credit", 0.00083))
    mcp_tools = getattr(adapter, "mcp_tools", None)
    started = time.perf_counter()

    try:
        mcp_client = mcp or FirecrawlMcp.from_env(tools=mcp_tools, shared=True)
        connect_lat_ms = int(mcp_client.connect() or 0)
        try:
            tools = mcp_client.tool_specs(allow_fetch=allow_fetch, max_results=MAX_RESULTS)
        except TypeError:
            tools = mcp_client.tool_specs(allow_fetch=allow_fetch)
        instructions = mcp_client.system_instructions(allow_fetch=allow_fetch)
    except McpConnectionError as exc:
        run.searches.append(SearchRecord(
            1, "mcp:connect", "error", exc.latency_ms, 0.0, [], str(exc),
            total_ms=exc.latency_ms, attempts=1, raw_request={"tool": "mcp:connect"},
        ))
        run.notes.append(str(exc))
        run.wall_ms += exc.latency_ms
        run.elapsed_ms = int((time.perf_counter() - started) * 1000)
        return run

    # Include any actual handshake latency in wall_ms and fold it onto the first recorded search call.
    run.wall_ms += connect_lat_ms
    pending_connect_ms = connect_lat_ms

    free_names = [t["name"] for t in tools if mcp_client.is_free(t["name"])]
    fetch_names = [t["name"] for t in tools if mcp_client.is_fetch(t["name"])]
    paid_names = [t["name"] for t in tools if not mcp_client.is_free(t["name"]) and not mcp_client.is_fetch(t["name"])]
    budget_parts: list[str] = []
    if free_names:
        budget_parts.append(
            f"Catalogue lookups ({', '.join(free_names)}) are free, do not consume the search budget, "
            f"and can run in the same turn alongside paid calls."
        )
    if paid_names:
        budget_parts.append(
            f"Paid data calls ({', '.join(paid_names)}) count against the {run.max_searches}-search budget: "
            f"each firecrawl_search call and each capability entry in alexandria_library_read.calls counts as one search."
        )
    if fetch_names:
        budget_parts.append(
            f"Page fetches ({', '.join(fetch_names)}) count against the {run.max_fetches}-fetch budget "
            f"and are allowed only for URLs that appeared in earlier tool results."
        )

    mcp_conversation: list[dict[str, Any]] = [conversation[0]]
    if instructions:
        mcp_conversation.append({"role": "system", "content": instructions})
    if budget_parts:
        mcp_conversation.append({"role": "system", "content": " ".join(budget_parts)})
    mcp_conversation.extend(conversation[1:])

    seen_urls: set[str] = set()
    paid_searches = 0
    free_lookups = 0
    failed_paid_calls = 0
    account_failed = False
    max_free = max(2, run.max_searches)
    max_failed_paid = max(2, run.max_searches)

    for _turn in range(SAFETY_MAX_TURNS):
        budget_left = (
            not account_failed
            and failed_paid_calls < max_failed_paid
            and (paid_searches < run.max_searches or len(run.fetches) < run.max_fetches)
        )
        t0 = time.perf_counter()
        waits: list[float] = []
        response = _create_with_backoff(
            client,
            wait=waits,
            model=run.model,
            reasoning={"effort": effort},
            tools=tools if budget_left else [],
            input=mcp_conversation,
            max_output_tokens=64_000,
            store=False,
            include=["reasoning.encrypted_content"],
        )
        waited_ms = int(sum(waits) * 1000)
        turn_llm_ms = int((time.perf_counter() - t0) * 1000) - waited_ms
        run.llm_ms += turn_llm_ms
        run.model_wait_ms += waited_ms
        run.turn_llm_ms.append(turn_llm_ms)
        run.turns += 1
        _record_usage(run, response)

        calls = [i for i in (_get(response, "output") or []) if _get(i, "type") == "function_call"]
        run.wall_ms += turn_llm_ms
        turn_tool_ms = 0
        if not calls:
            run.answer = _final_text(_get(response, "output_text") or "")
            run.finished = True
            break

        for item in _get(response, "output") or []:
            mcp_conversation.append(_as_input(item))

        for call in calls:
            name, args = _get(call, "name"), _args(call)
            if mcp_client.is_free(name):
                if free_lookups >= max_free:
                    mcp_conversation.append(_tool_output(call, {
                        "error": f"free catalogue lookup limit ({max_free}) reached; proceed with paid data calls or write your final answer",
                    }))
                    continue
                mcp_call = mcp_client.call(name, args)
                call_handshake = int(getattr(mcp_call, "handshake_ms", 0) or 0)
                turn_tool_ms = max(turn_tool_ms, mcp_call.latency_ms + call_handshake)
                run.catalog_lookups.append({
                    "seq": len(run.catalog_lookups) + 1,
                    "tool": name,
                    "command": str(args.get("command") or ""),
                    "status": "error" if mcp_call.is_error else "ok",
                    "latency_ms": mcp_call.latency_ms + call_handshake,
                    "cost_usd": 0.0,
                    "error": mcp_call.error,
                })
                if not mcp_call.is_error:
                    free_lookups += 1
                    seen_urls.update(urls_in(mcp_call.text))
                mcp_conversation.append(_tool_output(call, (
                    {"tool": name, "result": mcp_call.text[:MCP_RESULT_CHARS]}
                    if not mcp_call.is_error
                    else {"tool": name, "error": mcp_call.error or "error"}
                )))
            elif mcp_client.is_fetch(name):
                if not allow_fetch:
                    mcp_conversation.append(_tool_output(call, {"error": "page fetching is disabled in this mode"}))
                    continue
                url = str(args.get("url") or "").strip()
                objective = str(args.get("objective") or "")
                if len(run.fetches) >= run.max_fetches:
                    mcp_conversation.append(_tool_output(call, {
                        "error": "fetch budget exhausted; no more tool calls are possible. Write your final answer now, in the Answer / Sources format, with what you have",
                    }))
                    continue
                normalized_url = url if url.startswith(("http://", "https://")) else f"https://{url}"
                if url not in seen_urls and normalized_url not in seen_urls:
                    run.notes.append(f"rejected fetch of unseen URL: {url}")
                    mcp_conversation.append(_tool_output(call, {
                        "error": "you can only fetch URLs that appeared in earlier search results",
                    }))
                    continue
                mcp_call = mcp_client.call(name, args)
                call_handshake = int(getattr(mcp_call, "handshake_ms", 0) or 0)
                turn_tool_ms = max(turn_tool_ms, mcp_call.latency_ms + call_handshake)
                if mcp_call.is_error:
                    cost_usd: float | None = 0.0
                else:
                    credits, _ = extract_mcp_credits_detail(mcp_call.text, name, raw=mcp_call.raw, arguments=args)
                    cost_usd = round(credits * credit_usd, 6) if credits is not None else None
                run.fetches.append(FetchRecord(
                    len(run.fetches) + 1, url, objective, "error" if mcp_call.is_error else "ok",
                    mcp_call.latency_ms + call_handshake, cost_usd, normalized_url, "",
                    mcp_call.text[:FETCH_MAX_CHARS] if not mcp_call.is_error else "",
                    len(mcp_call.text) > FETCH_MAX_CHARS if not mcp_call.is_error else False,
                    mcp_call.error, None, total_ms=mcp_call.total_ms + call_handshake, attempts=mcp_call.attempts,
                ))
                mcp_conversation.append(_tool_output(call, (
                    {"tool": name, "url": normalized_url, "text": mcp_call.text[:FETCH_MAX_CHARS]}
                    if not mcp_call.is_error
                    else {"tool": name, "error": mcp_call.error or "error"}
                )))
            elif name in paid_names:
                raw_calls = args.get("calls") if name == "alexandria_library_read" else None
                n_ops = len(raw_calls) if isinstance(raw_calls, list) and len(raw_calls) > 0 else 1
                remaining = run.max_searches - paid_searches
                if remaining <= 0:
                    mcp_conversation.append(_tool_output(call, {
                        "error": "search budget exhausted; no more tool calls are possible. Write your final answer now, in the Answer / Sources format, with what you have",
                    }))
                    continue
                if n_ops > remaining:
                    mcp_conversation.append(_tool_output(call, {
                        "error": f"not run: {name} requested {n_ops} capabilities but only {remaining} search(es) remain in budget; reduce calls to at most {remaining}",
                        "searches_left": remaining,
                    }))
                    continue
                call_args = dict(args)
                if name == "firecrawl_search":
                    call_args = _normalize_search_args(call_args, max_results=MAX_RESULTS, allow_fetch=allow_fetch)
                mcp_call = mcp_client.call(name, call_args)
                call_handshake = int(getattr(mcp_call, "handshake_ms", 0) or 0)
                turn_tool_ms = max(turn_tool_ms, mcp_call.latency_ms + call_handshake)
                folded_connect = pending_connect_ms
                pending_connect_ms = 0
                record_latency_ms = mcp_call.latency_ms + call_handshake + folded_connect
                record_total_ms = mcp_call.total_ms + call_handshake + folded_connect

                hits: list[dict[str, Any]] = []
                if mcp_call.is_error:
                    cost_usd = 0.0
                    failed_paid_calls += 1
                    if error_class("error", mcp_call.error) == "account":
                        account_failed = True
                else:
                    credits, _ = extract_mcp_credits_detail(
                        mcp_call.text, name, raw=mcp_call.raw, arguments=call_args,
                    )
                    if credits is None:
                        cost_usd = None
                        run.notes.append(f"missing reported credits for {name}; cost_usd is unknown")
                    else:
                        cost_usd = round(credits * credit_usd, 6)
                    paid_searches += n_ops
                    seen_urls.update(urls_in(mcp_call.text))
                    if name == "firecrawl_search":
                        hits = parse_mcp_search_hits(mcp_call.text, mcp_call.raw, call_args["limit"])
                    elif name == "alexandria_library_read":
                        hits = parse_alexandria_hits(mcp_call.text, mcp_call.raw)

                run.searches.append(SearchRecord(
                    len(run.searches) + 1,
                    _mcp_query_label(name, call_args),
                    "error" if mcp_call.is_error else "ok",
                    record_latency_ms,
                    cost_usd,
                    hits,
                    mcp_call.error,
                    mcp_call.raw if mcp_call.raw is not None else mcp_call.text[:MCP_RESULT_CHARS],
                    total_ms=record_total_ms,
                    attempts=mcp_call.attempts,
                    objective=str(call_args.get("objective") or ""),
                    raw_request={"tool": name, "arguments": call_args},
                    connect_ms=mcp_call.connect_ms,
                ))
                mcp_conversation.append(_tool_output(call, (
                    {"tool": name, "result": mcp_call.text[:MCP_RESULT_CHARS]}
                    if not mcp_call.is_error
                    else {"tool": name, "error": mcp_call.error or "error"}
                )))
            else:
                mcp_conversation.append(_tool_output(call, {"error": f"unknown tool {name}"}))
        run.wall_ms += turn_tool_ms
    else:
        run.notes.append("hit the safety turn cap without a final answer")

    run.elapsed_ms = int((time.perf_counter() - started) * 1000)
    return run
