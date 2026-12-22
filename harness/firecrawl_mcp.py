"""Minimal client for the hosted Firecrawl MCP server (streamable HTTP, JSON-RPC 2.0).

The `firecrawl_mcp` (Scout + Alexandria) setup hands the agent Firecrawl's hosted MCP tools instead of a single
`web_search` function: web search (`firecrawl_search`), page scrape (`firecrawl_scrape`, only when page fetching
is enabled), and the Alexandria data library (`alexandria_library_search` for free catalogue browsing and
`alexandria_library_read` for typed provider reads across SEC EDGAR, market quotes, financials, FRED, and more).

Transport reuses `harness.search_api.session_for` and `connect_ms()` so persistent connections stay pooled across
threads and DNS/TCP/TLS setup is excluded from tool latency just like every other adapter in OpenFinSearch.
Shared initialized sessions cache immutable `tools/list` specs and server instructions across concurrent workers,
reconnecting automatically only on session expiry.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from . import search_api

logger = logging.getLogger(__name__)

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
# Paid variable-cost tools whose pricing depends on the provider/capability called; missing credits must be flagged.
VARIABLE_PAID_TOOLS = ("alexandria_library_read",)
PROTOCOL_VERSION = "2025-03-26"
MAX_TOOL_DESCRIPTION = 1024  # OpenAI function-tool description limit
MCP_RESULT_CHARS = 32_000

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
_SESSION_EXPIRED_PHRASES = (
    "session not found",
    "invalid session",
    "session expired",
    "unknown session",
    "mcp-session-id",
)

_SHARED_SESSIONS: dict[tuple[str, str, tuple[str, ...]], "FirecrawlMcp"] = {}
_SHARED_SESSIONS_LOCK = threading.Lock()


def clear_shared_sessions() -> None:
    """Clear process-wide shared MCP sessions (intended for tests)."""
    with _SHARED_SESSIONS_LOCK:
        _SHARED_SESSIONS.clear()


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


def _search_fallback_credits(arguments: dict[str, Any] | None) -> float:
    """Fallback credits for `firecrawl_search` when a reply omits `creditsUsed`: ceil(limit / 10) * 2."""
    raw_limit = arguments.get("limit") if isinstance(arguments, dict) else None
    if isinstance(raw_limit, bool) or not isinstance(raw_limit, (int, float)) or raw_limit <= 0:
        limit = 10
    else:
        limit = int(raw_limit)
    return float(math.ceil(limit / 10) * 2)


def extract_mcp_credits_detail(
    text: str,
    tool_name: str,
    raw: Any = None,
    arguments: dict[str, Any] | None = None,
) -> tuple[float | None, bool]:
    """Read exact Firecrawl credits reported in an MCP tool reply.

    Returns `(credits, reported)`:
    - `reported=True` when credits came directly from the server payload (`text` JSON or `raw["structuredContent"]`).
    - For free tools (`alexandria_library_search`), returns `(0.0, True)`.
    - For fixed-rate tools (`firecrawl_search`, `firecrawl_scrape`), falls back to list credits
      (`ceil(limit / 10) * 2` for search, `1.0` for scrape) with `reported=False`.
    - For paid variable tools (`alexandria_library_read`), never silently substitutes `0.0`: returns `(None, False)`
      and logs a warning so callers can flag missing billing metadata.
    """
    if tool_name in FREE_TOOLS:
        return 0.0, True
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
            return found, True
    if tool_name == "firecrawl_search":
        return _search_fallback_credits(arguments), False
    if tool_name == "firecrawl_scrape":
        return 1.0, False
    if tool_name in VARIABLE_PAID_TOOLS:
        logger.warning("Firecrawl MCP tool %s returned no reported credits; cost cannot be verified", tool_name)
        return None, False
    return 0.0, False


def extract_mcp_credits(
    text: str,
    tool_name: str,
    raw: Any = None,
    arguments: dict[str, Any] | None = None,
) -> float | None:
    """Read exact Firecrawl credits reported in an MCP tool reply, or None for variable paid tools missing credits."""
    credits, _ = extract_mcp_credits_detail(text, tool_name, raw=raw, arguments=arguments)
    return credits


def _is_session_expired(status: int, reply: dict[str, Any]) -> bool:
    if status == 404:
        return True
    err = reply.get("error")
    msg = (err.get("message") if isinstance(err, dict) else str(err or "")).lower()
    return any(phrase in msg for phrase in _SESSION_EXPIRED_PHRASES)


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
    handshake_ms: int = 0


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
    _connect_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)
    _id_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    @classmethod
    def from_env(
        cls,
        tools: tuple[str, ...] | list[str] | None = None,
        *,
        shared: bool = True,
        **kwargs: Any,
    ) -> "FirecrawlMcp":
        key = (os.environ.get("FIRECRAWL_API_KEY") or "").strip()
        if not key:
            raise RuntimeError("FIRECRAWL_API_KEY is not set")
        url = (os.environ.get("FIRECRAWL_MCP_URL") or DEFAULT_URL).strip()
        tool_tuple = tuple(tools or DEFAULT_TOOLS)
        if not shared or kwargs:
            return cls(api_key=key, url=url, tools=tool_tuple, **kwargs)
        key_hash = hashlib.sha256(key.encode("utf-8")).hexdigest()
        cache_key = (url, key_hash, tool_tuple)
        with _SHARED_SESSIONS_LOCK:
            client = _SHARED_SESSIONS.get(cache_key)
            if client is None:
                client = cls(api_key=key, url=url, tools=tool_tuple)
                _SHARED_SESSIONS[cache_key] = client
            return client

    def _alloc_id(self) -> int:
        with self._id_lock:
            self._next_id += 1
            return self._next_id

    # ---- transport -------------------------------------------------------------------------------------------
    def _post_once(self, body: dict[str, Any]) -> tuple[int, list[dict[str, Any]], int, int, str | None]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Authorization": f"Bearer {self.api_key}",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
        }
        sid = self.session_id
        if sid:
            headers["Mcp-Session-Id"] = sid
        req_fn = self.request_fn or search_api.session_for(self.url).request
        connect_before = search_api.connect_ms()
        t0 = time.perf_counter()
        try:
            resp = req_fn(method="POST", url=self.url, headers=headers, json=body, timeout=self.timeout)
            setup = search_api.connect_ms() - connect_before
            latency = max(0, round((time.perf_counter() - t0) * 1000 - setup))
            status = int(resp.status_code)
            resp_sid = resp.headers.get("Mcp-Session-Id") if hasattr(resp, "headers") and resp.headers else None
            if resp_sid:
                self.session_id = resp_sid
            raw = str(getattr(resp, "text", "") or "")
        except Exception as exc:  # noqa: BLE001
            setup = search_api.connect_ms() - connect_before
            latency = max(0, round((time.perf_counter() - t0) * 1000 - setup))
            return 0, [], latency, round(setup), f"{type(exc).__name__}: {exc}"

        if status >= 400:
            return status, [{"error": {"message": raw[:800]}}], latency, round(setup), None

        messages: list[dict[str, Any]] = []
        # Split strictly on ASCII LF after CRLF normalization — never str.splitlines(), which breaks JSON strings
        # containing Unicode line/paragraph separators (U+2028 / U+2029).
        has_sse_data = False
        for line in raw.replace("\r\n", "\n").split("\n"):
            if line.startswith("data:"):
                has_sse_data = True
                payload = line[5:].strip()
                if not payload or payload == "[DONE]":
                    continue
                try:
                    parsed = json.loads(payload)
                    if isinstance(parsed, dict):
                        messages.append(parsed)
                except json.JSONDecodeError:
                    continue
        if not messages and not has_sse_data and raw.strip():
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
        req_id = self._alloc_id()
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

    def connect(self, *, force: bool = False) -> int:
        """Ensure the MCP session is initialized and `tools/list` is cached.

        Thread-safe single-flight initialization. Returns the handshake latency in ms performed during this call
        (`0` when reusing an already-initialized session).
        """
        if self._specs and not force:
            return 0
        with self._connect_lock:
            if self._specs and not force:
                return 0
            if force:
                self.session_id = None
                self._specs = []
            handshake_ms = 0
            status, reply, latency, _total, _attempts, _conn = self._rpc("initialize", {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "openbenchmarks-openfinsearch", "version": "1"},
            })
            handshake_ms += latency
            if "result" not in reply:
                msg = (reply.get("error") or {}).get("message") or str(reply)[:800]
                raise McpConnectionError(_format_mcp_error(status, f"MCP initialize failed: {msg}"),
                                         http_status=status, latency_ms=handshake_ms)
            self.instructions = str(reply["result"].get("instructions") or "")
            _, _, notif_lat, _, _ = self._post_once({"jsonrpc": "2.0", "method": "notifications/initialized"})
            handshake_ms += notif_lat
            status, reply, latency, _total, _attempts, _conn = self._rpc("tools/list")
            handshake_ms += latency
            if "result" not in reply:
                msg = (reply.get("error") or {}).get("message") or str(reply)[:800]
                raise McpConnectionError(_format_mcp_error(status, f"MCP tools/list failed: {msg}"),
                                         http_status=status, latency_ms=handshake_ms)
            listed = {
                tool["name"]: tool
                for tool in reply["result"].get("tools", [])
                if isinstance(tool, dict) and tool.get("name")
            }
            missing = [name for name in self.tools if name not in listed]
            if missing:
                # Firecrawl MCP serves a short keyless tool list (no Alexandria tools) on HTTP 200 when a key is
                # invalid or lacks Alexandria access. Mark as HTTP 401 so error classification treats it as `account`.
                auth_missing = any(name.startswith("alexandria_") for name in missing)
                prefix = "HTTP 401: " if auth_missing and status < 400 else ""
                err = f"{prefix}MCP server does not list {missing}; listed: {sorted(listed)}"
                raise McpConnectionError(_format_mcp_error(status, err) if not prefix else err,
                                         http_status=401 if auth_missing and status < 400 else status,
                                         latency_ms=handshake_ms)
            self._specs = [listed[name] for name in self.tools]
            return handshake_ms

    # ---- what the model sees ---------------------------------------------------------------------------------
    def tool_specs(self, *, allow_fetch: bool = True, max_results: int | None = None) -> list[dict[str, Any]]:
        """OpenAI Responses function tools built from the server's own tool names, descriptions and input schemas.

        When `allow_fetch` is False (OpenFinSearch `--mode search` and `live-filings`), `firecrawl_scrape` is omitted
        and `scrapeOptions` is stripped from `firecrawl_search` so page fetching stays strictly disabled.
        `categories` and `lane` are always stripped from `firecrawl_search` (and `limit` is stripped when `max_results`
        is pinned) so the agent cannot starve web recall or trigger invalid-category errors.
        """
        self.connect()
        out = []
        for spec in self._specs:
            if spec["name"] in FETCH_TOOLS and not allow_fetch:
                continue
            description, _ = _split_description(_normalize_description(spec))
            parameters = copy.deepcopy(spec.get("inputSchema") or {"type": "object", "properties": {}})
            parameters.pop("$schema", None)
            if spec["name"] == "firecrawl_search":
                props = parameters.get("properties")
                if isinstance(props, dict):
                    removed = {"categories", "lane"}
                    if not allow_fetch:
                        removed.add("scrapeOptions")
                    if max_results is not None:
                        removed.add("limit")
                    for key in removed:
                        props.pop(key, None)
                    req = parameters.get("required")
                    if isinstance(req, list):
                        parameters["required"] = [r for r in req if r not in removed]
            out.append({
                "type": "function",
                "name": spec["name"],
                "description": description,
                "parameters": parameters,
                "strict": False,
            })
        return out

    def system_instructions(self, *, allow_fetch: bool = True) -> str:
        """Return any tool-description tail clipped by OpenAI's 1,024-char limit, plus the server's `initialize`
        instructions only when `FIRECRAWL_MCP_INSTRUCTIONS=1` is explicitly enabled (default `"0"`)."""
        self.connect()
        parts: list[str] = []
        if os.environ.get("FIRECRAWL_MCP_INSTRUCTIONS", "0") == "1" and self.instructions:
            parts.append(self.instructions)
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
        handshake_ms = self.connect()
        if name not in self.tools:
            return McpCall(name, arguments, "", True, 0, 0, error=f"unknown tool {name}", handshake_ms=handshake_ms)
        status, reply, latency, total_ms, attempts, conn_ms = self._rpc(
            "tools/call", {"name": name, "arguments": arguments}
        )
        # Reconnect once if a cached session expired server-side (HTTP 404 or session-expired error)
        if "result" not in reply and self.session_id and _is_session_expired(status, reply):
            handshake_ms += self.connect(force=True)
            status, reply, latency, retry_total, retry_attempts, conn_ms = self._rpc(
                "tools/call", {"name": name, "arguments": arguments}
            )
            total_ms += retry_total
            attempts += retry_attempts

        if "result" not in reply:
            message = (reply.get("error") or {}).get("message") or str(reply)[:800]
            return McpCall(
                name, arguments, "", True, status, latency,
                error=_format_mcp_error(status, message),
                total_ms=total_ms, attempts=attempts, connect_ms=conn_ms, handshake_ms=handshake_ms,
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
            error=err, raw=result, total_ms=total_ms, attempts=attempts, connect_ms=conn_ms, handshake_ms=handshake_ms,
        )


def urls_in(text: str) -> list[str]:
    """http(s) URLs found in a tool reply, for enforcing the seen-URL fetch guard."""
    return [m.rstrip(').,"\'>]') for m in re.findall(r"https?://[^\s\"'<>)\]]+", text or "")]
