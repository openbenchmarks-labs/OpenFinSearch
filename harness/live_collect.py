"""Live lookup, step 1: ask every search API for each stock's closing price at set delays after the close.

Stocks are asked for the official close of --date (16:00 New York time, 13:00 on half days). At the close + each
delay every item is sent once to every vendor, with a different query wording at each delay (WORDINGS); each row
keeps its actual send time, so a late batch is graded by when it was really sent. A failed call is sent
again 1 s and then 3 s later (not for account errors: credits, spend cap); the row keeps the send time of the
attempt it reports.

Calls are paced per API key, not per setup: setups that share a key (the Exa types, the Parallel modes)
share one budget, which is how the vendors enforce their limits. Each tool's pacing is `live_limit` in
tools/<tool>.yaml.

Output: runs/live/<stamp>/ with config.json and raw.jsonl. Grade it with `finsearch live-grade <run dir>`
once the answer keys cover the run (judge/live_answer_keys.py).
"""

from __future__ import annotations

import collections
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time as dtime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from . import adapters

ET = ZoneInfo("America/New_York")
UTC = timezone.utc
DEFAULT_OFFSETS = (5, 300, 3600)   # 5 s, 5 min, 1 h after the close

# NYSE / Nasdaq calendar from nyse.com/trade/hours-calendars (2027 read 2026-12-02). Other years: pass --close-time.
# 2027: Juneteenth, Independence Day and Christmas are observed on Jun 18, Jul 5 and Dec 24; New Year's Day 2028
# falls on a Saturday and is not observed on Fri Dec 31, 2027.
HOLIDAYS = {date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16), date(2026, 4, 3), date(2026, 5, 25),
            date(2026, 6, 19), date(2026, 7, 3), date(2026, 9, 7), date(2026, 11, 26), date(2026, 12, 25),
            date(2027, 1, 1), date(2027, 1, 18), date(2027, 2, 15), date(2027, 3, 26), date(2027, 5, 31),
            date(2027, 6, 18), date(2027, 7, 5), date(2027, 9, 6), date(2027, 11, 25), date(2027, 12, 24)}
HALF_DAYS = {date(2026, 11, 27), date(2026, 12, 24), date(2027, 11, 26)}   # close at 13:00 New York time
CALENDAR_YEARS = {2026, 2027}

# One wording per delay, in this order (the board's runs use the same list), so no query string is sent twice in a
# run and a vendor's cache for an earlier delay can't answer a later one. --item-template sends each item's
# query_template at every delay instead.
WORDINGS = ["{ticker} closing price {date}", "{name} ({ticker}) stock close {date}",
            "{ticker} stock price at close {date}", "what did {ticker} close at on {date}",
            "{name} share price close {date}", "{ticker} close {date}", "{name} stock closing price {date}"]


def live_limits() -> dict[str, dict]:
    """Pacing per API key, set from the limits the vendors enforced in our runs. Others: 10 calls in flight."""
    return {k.split("_")[0]: a.live_limit for k, a in adapters.REGISTRY.items() if a.live_limit}


class Limit:
    """Requests per second, a rolling 60 s budget and calls in flight, for one API key."""

    def __init__(self, rps: float | None = None, per_minute: int | None = None, concurrent: int = 10):
        self.sem = threading.BoundedSemaphore(concurrent)
        self.gap = 1 / rps if rps else 0.0
        self.per_minute = per_minute
        self.lock = threading.Lock()
        self.next_ok = 0.0
        self.sent: collections.deque[float] = collections.deque()

    def acquire(self) -> None:
        self.sem.acquire()
        while True:
            with self.lock:
                now = time.time()
                while self.sent and now - self.sent[0] >= 60:
                    self.sent.popleft()
                wait = self.next_ok - now
                if self.per_minute and len(self.sent) >= self.per_minute:
                    wait = max(wait, 60 - (now - self.sent[0]))
                if wait <= 0:
                    self.next_ok = now + self.gap
                    self.sent.append(now)
                    return
            time.sleep(min(wait, 0.25))

    def release(self) -> None:
        self.sem.release()

    def __enter__(self) -> None:
        self.acquire()

    def __exit__(self, *_exc) -> None:
        self.release()


_limits: dict[str, Limit] = {}
_limits_lock = threading.Lock()


def limit_for(vendor: str) -> Limit:
    key = vendor.split("_")[0]
    with _limits_lock:
        if key not in _limits:
            _limits[key] = Limit(**live_limits().get(key, {"concurrent": 10}))
        return _limits[key]


LOCAL_ERRORS = ("NewConnectionError", "NameResolutionError", "getaddrinfo", "SSLError", "Too many open files")
CREDIT_TEXT = ("insufficient_quota", "INSUFFICIENT_FUNDS", "pay-as-you-go", "add credits")


def error_class(status: str, error: str | None) -> str | None:
    """Why a call failed: local (this host or network), account (credits, spend cap), rate_limit, vendor.

    An HTTP status decides first: 401, 402, 433 or credit text are account, 429 is rate_limit, any other is vendor.
    Without one, only a connection that could not be opened (DNS, TLS, refused, our open-file limit) is local;
    a reset, an aborted connection or a timeout is the vendor's."""
    if status == "ok":
        return None
    e = str(error or "")
    if m := re.match(r"HTTP (\d{3})", e):
        code = int(m.group(1))
        if code in (401, 402, 433) or any(k in e for k in CREDIT_TEXT):
            return "account"
        return "rate_limit" if code == 429 else "vendor"
    if any(k in e for k in LOCAL_ERRORS):
        return "local"
    if any(k in e for k in CREDIT_TEXT):
        return "account"
    return "vendor"


# Failures on our side (this host or network, our credits or spend cap, our rate limit): the answer is left out of
# accuracy and counted by class. A "vendor" failure (5xx, timeout, reset, other 4xx) is the vendor's miss: wrong.
OURS = frozenset({"local", "account", "rate_limit"})
ERROR_CLASSES = ("local", "account", "rate_limit", "vendor")   # every value error_class returns, in table order


def close_time(d: date, override: str = "") -> datetime:
    """The official close of trading day d, in UTC."""
    if override:
        return datetime.combine(d, dtime.fromisoformat(override), ET).astimezone(UTC)
    if d.year not in CALENDAR_YEARS:
        raise SystemExit(f"no exchange calendar for {d.year}; pass --close-time HH:MM (New York time)")
    if d.weekday() >= 5 or d in HOLIDAYS:
        raise SystemExit(f"{d} is not a trading day")
    return datetime.combine(d, dtime(13 if d in HALF_DAYS else 16), ET).astimezone(UTC)


def date_text(t: datetime) -> str:
    return f"{t:%B} {t.day}, {t.year}"


def query_for(item: dict, template: str, when_day: str) -> str:
    t = template.replace("{{date}}", "{date}")
    return t.format(name=item["name"], ticker=item["ticker"], date=when_day)


RETRY_WAITS_S = (1, 3)   # a failed call (vendor error, rate limit, our network) is sent again after these waits


def _call(vendor: str, query: str, base: dict) -> dict:
    """One search, retried on transient failures; account errors are not retried. "attempts" and
    "earlier_errors" record the retries."""
    earlier: list[str] = []
    for attempt in range(len(RETRY_WAITS_S) + 1):
        row = _call_once(vendor, query, base)
        if row["status"] == "ok" or row["error_class"] == "account" or attempt == len(RETRY_WAITS_S):
            break
        earlier.append(f"{row['error_class']}: {row['error']}"[:200])
        time.sleep(RETRY_WAITS_S[attempt])
    return row | {"attempts": attempt + 1, "earlier_errors": earlier}


def _call_once(vendor: str, query: str, base: dict) -> dict:
    lim = limit_for(vendor)
    lim.acquire()
    try:
        sent = time.time()
        try:
            vc = adapters.search(vendor, query, max_results=10, live=True)   # live hook: Tako data cards
            status, error, hits, cost = vc.status, vc.error, vc.hits or [], vc.cost_usd
        except Exception as exc:  # noqa: BLE001
            status, error, hits, cost = "error", str(exc)[:300], [], None
        recv = time.time()
    finally:
        lim.release()
    return base | {"vendor": vendor, "query": query, "t_sent": sent, "t_received": recv,
                   "latency_ms": round((recv - sent) * 1000), "status": status, "error": error,
                   "error_class": error_class(status, error), "vendor_cost_usd": cost, "n_hits": len(hits),
                   "hits": hits}


def collect(items: list[dict], vendor_keys: list[str], *, out_dir: Path, trade_date: date, offsets: list[int],
            close_override: str = "", rotate_wordings: bool = True, per_vendor_concurrency: int = 20) -> Path:
    close = close_time(trade_date, close_override)
    when_day = date_text(close.astimezone(ET))
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = {"trade_date": trade_date.isoformat(), "close": close.isoformat(), "offsets": offsets,
           "vendors": vendor_keys, "when_day": when_day, "rotate_wordings": rotate_wordings,
           "items": items, "limits": live_limits()}
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"{len(items)} items x {len(vendor_keys)} vendors at +{offsets}s after {close.isoformat()} -> {out_dir}",
          flush=True)

    raw = open(out_dir / "raw.jsonl", "a")
    lock = threading.Lock()
    pools = {v: ThreadPoolExecutor(max_workers=per_vendor_concurrency) for v in vendor_keys}
    finishers = []

    def finish(off, fire, jobs):
        rows = [j.result() for j in jobs]       # collected off the main thread so the next send is never late
        bad = collections.Counter(f"{r['vendor']}:{r['error_class']}" for r in rows if r["status"] != "ok")
        lat = sorted(r["latency_ms"] for r in rows)
        with lock:
            for r in rows:
                raw.write(json.dumps(r, default=str) + "\n")
            raw.flush()
            print(f"+{off}s: {len(rows)} calls, last sent {max(r['t_sent'] for r in rows) - fire:+.1f}s, "
                  f"latency median {lat[len(lat) // 2]} ms, not ok {sum(bad.values())} {dict(bad.most_common(8))}",
                  flush=True)

    for i, off in enumerate(offsets):
        fire = close.timestamp() + off
        late = time.time() - fire
        if late > 2:
            print(f"+{off}s: {late:.0f}s late, sending anyway", flush=True)
        while (wait := fire - time.time()) > 0:
            time.sleep(min(wait, 0.05 if wait < 2 else 1))
        jobs = []
        for it in items:
            tpl = WORDINGS[i % len(WORDINGS)] if rotate_wordings else it["query_template"]
            q = query_for(it, tpl, when_day)
            base = {"offset_s": off, "id": it["id"], "asset": it["asset"], "ticker": it["ticker"], "name": it["name"],
                    "size": it.get("stratum") or it.get("size")}
            jobs += [pools[v].submit(_call, v, q, base) for v in vendor_keys]
        t = threading.Thread(target=finish, args=(off, fire, jobs))
        t.start()
        finishers.append(t)
    for t in finishers:
        t.join()
    for p in pools.values():
        p.shutdown()
    raw.close()
    print("collection done", flush=True)
    return out_dir
