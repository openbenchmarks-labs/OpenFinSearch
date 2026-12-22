"""Minimal client for the hosted Firecrawl MCP server (streamable HTTP, JSON-RPC 2.0).

The `firecrawl_mcp` (Scout + Alexandria) setup hands the agent Firecrawl's hosted MCP tools instead of a single
`web_search` function: web search (`firecrawl_search`), page scrape (`firecrawl_scrape`, only when page fetching
is enabled), and the Alexandria data library (`alexandria_library_search` for free catalogue browsing and
`alexandria_library_read` for typed provider reads across SEC EDGAR, market quotes, financials, FRED, and more).

Transport reuses `harness.search_api.session_for` and `connect_ms()` so persistent connections stay pooled across
threads and DNS/TCP/TLS setup is excluded from tool latency just like every other adapter in OpenFinSearch.
"""

from __future__ import annotations

import copy
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from . import search_api

DEFAULT_URL = "https://mcp.firecrawl.dev/v2/mcp"
# The core Scout + Alexandria tool set for financial research: web search, page scrape (search_fetch mode only),
# and Alexandria catalogue discovery + typed provider reads (SEC filings, live equity quotes, financials, FRED).
DEFAULT_TOOLS = (
    "firecrawl_search",
    "firecrawl_scrape",
    "alexandria_library_search",
    "alexandria_library_read",
)
# Catalogue browsing returns contracts, not data, and is free; it is not charged against the search budget.
FREE_TOOLS = ("alexandria_library_search",)
FETCH_TOOLS = ("firecrawl_scrape",)
PROTOCOL_VERSION = "2025-03-26"
MAX_TOOL_DESCRIPTION = 1024  # OpenAI function-tool description limit
MCP_RESULT_CHARS = 32_000

_MCP_FALLBACK_CREDITS = {
    "firecrawl_search": 2.0,
    "firecrawl_scrape": 1.0,
    "alexandria_library_search": 0.0,
    "alexandria_library_read": 0.0,
}
_MCP_CREDIT_KEYS = ("creditsCost", "creditsUsed", "credits_used", "credits")
_MCP_CREDIT_ERROR_PHRASES = (
    "insufficient credits",
    "out of credits",
    "payment required",
    "insufficient_quota",
    "add credits",
)
_MCP_AUTH_ERROR_PHRASES = (
    "api key is invalid",
    "invalid api key",
    "revoked",
    "unauthorized",
)


class McpConnectionError(RuntimeError):
    """Raised when the MCP session cannot initialize or list the configured tools."""

    def __init__(self, message: str, *, http_status: int = 0, latency_ms: int = 0):
        super().__init__(message)
        self.http_status = http_status
        self.latency_ms = latency_ms


def _normalize_description(spec: dict[str, Any]) -> str:
    return " ".join((spec.get("description") or "").split())


def _split_description(description: str) -> tuple[str, str]:
    """Keep the function-tool description within OpenAI's 1,024-char limit without losing its tail."""
    if len(description) <= MAX_TOOL_DESCRIPTION:
        return description, ""
    head = description[: MAX_TOOL_DESCRIPTION - 1]
    cut = head.rsplit(" ", 1)[0] if " " in head else head
    tail = description[len(cut):].lstrip()
    return cut + "…", tail


def _format_mcp_error(status: int, message: str, *, is_tool_error: bool = False) -> str:
    """Format MCP errors so `live_collect.error_class` and `judge.board_summary` classify them accurately.

    HTTP 401/402/429/5xx start with `HTTP <code>: `. Tool-level account errors delivered over HTTP 200 (invalid key,
    revoked key, exhausted credits) are prefixed with `HTTP 401:` or `HTTP 402:` so they classify as `account`.
    """
    msg = (message or "").strip()[:800]
    lower = msg.lower()
    if status and status >= 400:
        return f"HTTP {status}: {msg}" if not msg.startswith(f"HTTP {status}") else msg
    if is_tool_error:
        if any(phrase in lower for phrase in _MCP_CREDIT_ERROR_PHRASES):
            return f"HTTP 402: {msg}"
        if any(phrase in lower for phrase in _MCP_AUTH_ERROR_PHRASES):
            return f"HTTP 401: {msg}"
    return msg or (f"HTTP {status}: MCP error" if status else "MCP error")


def _extract_credits_from_obj(parsed: Any) -> float | None:
    if not isinstance(parsed, dict):
        return None
    data = parsed.get("data") if isinstance(parsed.get("data"), dict) else None
    metadata = parsed.get("metadata") if isinstance(parsed.get("metadata"), dict) else None
    data_meta = data.get("metadata") if isinstance(data, dict) and isinstance(data.get("metadata"), dict) else None
    for container in (parsed, data, metadata, data_meta):
        if not isinstance(container, dict):
            continue
        for key in _MCP_CREDIT_KEYS:
            val = container.get(key)
            if not isinstance(val, bool) and isinstance(val, (int, float)) and val >= 0:
                return float(val)
    if isinstance(data, dict) and isinstance(data.get("alexandria"), list):
        total = 0.0
        found = False
        for item in data["alexandria"]:
            if not isinstance(item, dict):
                continue
            for key in _MCP_CREDIT_KEYS:
                val = item.get(key)
                if not isinstance(val, bool) and isinstance(val, (int, float)) and val >= 0:
                    total += float(val)
                    found = True
                    break
        if found:
            return total
    providers = parsed.get("providers")
    if isinstance(providers, list):
        total = 0.0
        found = False
        for item in providers:
            if not isinstance(item, dict):
                continue
            val = item.get("credits")
            if not isinstance(val, bool) and isinstance(val, (int, float)) and val >= 0:
                total += float(val)
                found = True
        if found:
            return total
    return None


def extract_mcp_credits(text: str, tool_name: str, raw: Any = None) -> float:
    """Read exact Firecrawl credits reported in an MCP tool reply, falling back to list defaults."""
    candidates: list[Any] = []
    try:
        candidates.append(json.loads(text))
    except (TypeError, json.JSONDecodeError):
        pass
    if isinstance(raw, dict) and isinstance(raw.get("structuredContent"), dict):
        candidates.append(raw["structuredContent"])
    for parsed in candidates:
        found = _extract_credits_from_obj(parsed)
        if found is not None:
            return found
    return _MCP_FALLBACK_CREDITS.get(tool_name, 0.0)


@dataclass
class McpCall:
    name: str
    arguments: dict[str, Any]
    text: str
    is_error: bool
    http_status: int
    latency_ms: int
    error: str | None = None
    raw: Any = None
    total_ms: int = 0
    attempts: int = 1
    connect_ms: int = 0


@dataclass
class FirecrawlMcp:
    api_key: str
    url: str = DEFAULT_URL
    tools: tuple[str, ...] = DEFAULT_TOOLS
    timeout: float = 120.0
    retries: int = 3
    session_id: str | None = None
    # Server guidance from the initialize reply. Added to the system prompt as an MCP client would.
    instructions: str = ""
    request_fn: Callable[..., Any] | None = None
    sleep_fn: Callable[[float], None] = time.sleep
    _specs: list[dict[str, Any]] = field(default_factory=list)
    _next_id: int = 0

    @classmethod
    def from_env(cls, tools: tuple[str, ...] | list[str] | None = None, **kwargs: Any) -> "FirecrawlMcp":
        key = (os.environ.get("FIRECRAWL_API_KEY") or "").strip()
        if not key:
            raise RuntimeError("FIRECRAWL_API_KEY is not set")
        url = (os.environ.get("FIRECRAWL_MCP_URL") or DEFAULT_URL).strip()
        return cls(api_key=key, url=url, tools=tuple(tools or DEFAULT_TOOLS), **kwargs)

    # ---- transport -------------------------------------------------------------------------------------------
    def _post_once(self, body: dict[str, Any]) -> tuple[int, list[dict[str, Any]], int, int, str | None]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Authorization": f"Bearer {self.api_key}",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        req_fn = self.request_fn or search_api.session_for(self.url).request
        connect_before = search_api.connect_ms()
        t0 = time.perf_counter()
        try:
            resp = req_fn(method="POST", url=self.url, headers=headers, json=body, timeout=self.timeout)
            setup = search_api.connect_ms() - connect_before
            latency = max(0, round((time.perf_counter() - t0) * 1000 - setup))
            status = int(resp.status_code)
            sid = resp.headers.get("Mcp-Session-Id") if hasattr(resp, "headers") and resp.headers else None
            if sid:
                self.session_id = sid
            raw = str(getattr(resp, "text", "") or "")
        except Exception as exc:  # noqa: BLE001
            setup = search_api.connect_ms() - connect_before
            latency = max(0, round((time.perf_counter() - t0) * 1000 - setup))
            return 0, [], latency, round(setup), f"{type(exc).__name__}: {exc}"

        if status >= 400:
            return status, [{"error": {"message": raw[:800]}}], latency, round(setup), None

        messages: list[dict[str, Any]] = []
        for line in raw.splitlines():
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload:
                    try:
                        parsed = json.loads(payload)
                        if isinstance(parsed, dict):
                            messages.append(parsed)
                    except json.JSONDecodeError:
                        pass
        if not messages and raw.strip():
            try:
                parsed = json.loads(raw)
                messages = parsed if isinstance(parsed, list) else ([parsed] if isinstance(parsed, dict) else [])
            except json.JSONDecodeError:
                return status, [{"error": {"message": raw[:800]}}], latency, round(setup), None
        return status, messages, latency, round(setup), None

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> tuple[int, dict[str, Any], int, int, int, int]:
        """Run one JSON-RPC call with retries on 429/5xx and transient network errors.

        Returns (http_status, reply_dict, last_latency_ms, total_ms, attempts, last_connect_ms).
        """
        self._next_id += 1
        req_id = self._next_id
        body = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}
        connect_start = search_api.connect_ms()
        started = time.perf_counter()
        last_status = 0
        last_reply: dict[str, Any] = {"error": {"message": "no JSON-RPC reply"}}
        last_latency = 0
        last_connect = 0
        attempts = 0

        for attempt in range(1, self.retries + 2):
            attempts = attempt
            status, messages, latency, setup_ms, net_err = self._post_once(body)
            last_status, last_latency, last_connect = status, latency, setup_ms
            if net_err is not None:
                last_reply = {"error": {"message": net_err}}
                if attempt > self.retries:
                    break
                self.sleep_fn(min(2 ** (attempt - 1), 8))
                continue

            reply = None
            for message in messages:
                if message.get("id") == req_id or "result" in message or "error" in message:
                    reply = message
                    break
            last_reply = reply if reply is not None else {"error": {"message": "no JSON-RPC reply"}}
            if status in search_api.RETRYABLE_STATUS and attempt <= self.retries:
                self.sleep_fn(min(2 ** (attempt - 1), 8))
                continue
            break

        total_ms = max(0, round((time.perf_counter() - started) * 1000 - (search_api.connect_ms() - connect_start)))
        return last_status, last_reply, last_latency, total_ms, attempts, last_connect

    def connect(self) -> None:
        if self._specs:
            return
        status, reply, latency, _total, _attempts, _conn = self._rpc("initialize", {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "openbenchmarks-openfinsearch", "version": "1"},
        })
        if "result" not in reply:
            msg = (reply.get("error") or {}).get("message") or str(reply)[:800]
            raise McpConnectionError(_format_mcp_error(status, f"MCP initialize failed: {msg}"),
                                     http_status=status, latency_ms=latency)
        self.instructions = str(reply["result"].get("instructions") or "")
        self._post_once({"jsonrpc": "2.0", "method": "notifications/initialized"})
        status, reply, latency, _total, _attempts, _conn = self._rpc("tools/list")
        if "result" not in reply:
            msg = (reply.get("error") or {}).get("message") or str(reply)[:800]
            raise McpConnectionError(_format_mcp_error(status, f"MCP tools/list failed: {msg}"),
                                     http_status=status, latency_ms=latency)
        listed = {tool["name"]: tool for tool in reply["result"].get("tools", []) if isinstance(tool, dict) and tool.get("name")}
        missing = [name for name in self.tools if name not in listed]
        if missing:
            # Firecrawl MCP serves a short keyless tool list (no Alexandria tools) on HTTP 200 when a key is invalid
            # or lacks Alexandria access. Mark that as HTTP 401 so error classification treats it as an account error.
            auth_missing = any(name.startswith("alexandria_") for name in missing)
            prefix = "HTTP 401: " if auth_missing and status < 400 else ""
            err = f"{prefix}MCP server does not list {missing}; listed: {sorted(listed)}"
            raise McpConnectionError(_format_mcp_error(status, err) if not prefix else err,
                                     http_status=401 if auth_missing and status < 400 else status,
                                     latency_ms=latency)
        self._specs = [listed[name] for name in self.tools]

    # ---- what the model sees ---------------------------------------------------------------------------------
    def tool_specs(self, *, allow_fetch: bool = True) -> list[dict[str, Any]]:
        """OpenAI Responses function tools built from the server's own tool names, descriptions and input schemas.

        When `allow_fetch` is False (OpenFinSearch `--mode search` and `live-filings`), `firecrawl_scrape` is omitted
        and `scrapeOptions` is stripped from `firecrawl_search` so page fetching stays strictly disabled.
        """
        self.connect()
        out = []
        for spec in self._specs:
            if spec["name"] in FETCH_TOOLS and not allow_fetch:
                continue
            description, _ = _split_description(_normalize_description(spec))
            parameters = copy.deepcopy(spec.get("inputSchema") or {"type": "object", "properties": {}})
            parameters.pop("$schema", None)
            if not allow_fetch and spec["name"] == "firecrawl_search":
                props = parameters.get("properties")
                if isinstance(props, dict):
                    props.pop("scrapeOptions", None)
            out.append({
                "type": "function",
                "name": spec["name"],
                "description": description,
                "parameters": parameters,
                "strict": False,
            })
        return out

    def system_instructions(self, *, allow_fetch: bool = True) -> str:
        """The server's instructions for the model, plus any tool-description tail clipped by OpenAI's 1,024-char
        limit. `FIRECRAWL_MCP_INSTRUCTIONS=0` omits them (an ablation knob, not a setup)."""
        self.connect()
        if os.environ.get("FIRECRAWL_MCP_INSTRUCTIONS") == "0":
            return ""
        parts = [self.instructions] if self.instructions else []
        overflow: list[str] = []
        for spec in self._specs:
            if spec["name"] in FETCH_TOOLS and not allow_fetch:
                continue
            _, tail = _split_description(_normalize_description(spec))
            if tail:
                overflow.append(f"- {spec['name']} (continued): {tail}")
        if overflow:
            parts.append("Additional MCP tool descriptions:\n" + "\n".join(overflow))
        return "\n\n".join(parts)

    def is_free(self, name: str) -> bool:
        return name in FREE_TOOLS

    def is_fetch(self, name: str) -> bool:
        return name in FETCH_TOOLS

    # ---- calls -----------------------------------------------------------------------------------------------
    def call(self, name: str, arguments: dict[str, Any]) -> McpCall:
        self.connect()
        if name not in self.tools:
            return McpCall(name, arguments, "", True, 0, 0, error=f"unknown tool {name}")
        status, reply, latency, total_ms, attempts, conn_ms = self._rpc(
            "tools/call", {"name": name, "arguments": arguments}
        )
        if "result" not in reply:
            message = (reply.get("error") or {}).get("message") or str(reply)[:800]
            return McpCall(
                name, arguments, "", True, status, latency,
                error=_format_mcp_error(status, message),
                total_ms=total_ms, attempts=attempts, connect_ms=conn_ms,
            )
        result = reply["result"]
        parts = [c.get("text", "") for c in result.get("content", []) if isinstance(c, dict) and c.get("type") == "text"]
        text = "\n".join(part for part in parts if part)
        if not text and result.get("structuredContent") is not None:
            text = json.dumps(result["structuredContent"], ensure_ascii=False)
        is_error = bool(result.get("isError"))
        err = _format_mcp_error(status, text, is_tool_error=True) if is_error else None
        return McpCall(
            name, arguments, text, is_error, status, latency,
            error=err, raw=result, total_ms=total_ms, attempts=attempts, connect_ms=conn_ms,
        )


def urls_in(text: str) -> list[str]:
    """http(s) URLs found in a tool reply, for enforcing the seen-URL fetch guard."""
    return [m.rstrip(').,"\'>]') for m in re.findall(r"https?://[^\s\"'<>)\]]+", text or "")]
