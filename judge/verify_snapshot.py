"""Fail-closed pre-publish verification gate (`finsearch publish-check`).

Checks a candidate `/api/benchmarks` snapshot payload against `benchmark.yaml` and tool pricing:
1. Required top-level schema fields and CC-BY-4.0 attribution are present.
2. Every measured setup (excluding model baselines `no_search`, `openai_web_search`) has a numeric
   `pricing.list_usd` in `tools/<tool>.yaml`.
3. Per-cell unmeasured share (`judge_error` + `OURS` failures: `local`, `account`, `rate_limit`) does
   not exceed `not_measured_max` from `benchmark.yaml` (default `0.1`).
4. Run timestamp is within `refresh_days` from `benchmark.yaml` (default `30`).
5. When weekday live closing prices are attached, all expected delay windows (+5 s, +5 min, +1 h) are
   present and within `not_measured_max`.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from harness.agent import BASELINES

from .publish_payload import (
    BENCHMARK_YAML,
    TOOLS_DIR,
    build_publish_payload,
    load_benchmark_contract,
    load_setup_prices,
)

EXIT_OK = 0
EXIT_INVALID = 1
EXIT_BLOCKED = 2


def _parse_iso(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def verify_snapshot(
    payload: dict[str, Any],
    *,
    setup_prices: dict[str, float | None] | None = None,
    not_measured_max: float | None = None,
    refresh_days: int | None = None,
    now: datetime | None = None,
) -> list[str]:
    """Return a list of blocking violation strings (empty list = safe to publish)."""
    contract = load_benchmark_contract(BENCHMARK_YAML)
    max_unmeasured = contract["not_measured_max"] if not_measured_max is None else not_measured_max
    max_age_days = contract["refresh_days"] if refresh_days is None else refresh_days
    prices = load_setup_prices(TOOLS_DIR) if setup_prices is None else setup_prices
    ref_now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)

    errors: list[str] = []
    for req in ("schema_version", "benchmark", "license", "attribution", "generated_at", "boards"):
        if not payload.get(req):
            errors.append(f"schema: missing required field {req!r}")
    if payload.get("license") != "CC-BY-4.0":
        errors.append(f"schema: expected license CC-BY-4.0, got {payload.get('license')!r}")

    started_raw = (payload.get("run") or {}).get("started")
    started_dt = _parse_iso(started_raw)
    if started_raw and started_dt is None:
        errors.append(f"freshness: unparseable run.started timestamp {started_raw!r}")
    elif started_dt is not None:
        age_days = (ref_now - started_dt).total_seconds() / 86400.0
        if age_days > max_age_days:
            errors.append(
                f"freshness: run age {age_days:.1f}d exceeds refresh_days={max_age_days}"
            )

    seen_setups: set[str] = set()
    for task, entries in (payload.get("boards") or {}).items():
        if task == "all":
            continue
        for entry in entries:
            setup = str(entry["setup"])
            seen_setups.add(setup)
            if entry.get("not_measured_rate", 0.0) > max_unmeasured:
                errors.append(
                    f"not_measured: {task}/{setup} unmeasured rate {entry['not_measured_rate']:.1%} "
                    f"exceeds benchmark.yaml not_measured_max={max_unmeasured:.1%}"
                )

    live_closes = (payload.get("live") or {}).get("closing_prices")
    if live_closes is not None:
        expected = set(live_closes.get("expected_offsets_s") or [])
        present = set(live_closes.get("present_offsets_s") or [])
        missing = sorted(expected - present)
        if missing:
            errors.append(
                "live_windows: missing closing-price delay offset(s) "
                + ", ".join(f"+{o}s" for o in missing)
            )
        for entry in live_closes.get("setups") or []:
            setup = str(entry["setup"])
            seen_setups.add(setup)
            if entry.get("not_measured_rate", 0.0) > max_unmeasured:
                errors.append(
                    f"live_not_measured: closing_prices/{setup} unmeasured rate "
                    f"{entry['not_measured_rate']:.1%} exceeds not_measured_max={max_unmeasured:.1%}"
                )

    for setup in sorted(seen_setups):
        if setup in BASELINES:
            continue
        if prices.get(setup) is None:
            errors.append(f"pricing: setup {setup!r} is missing numeric pricing.list_usd in tools/*.yaml")

    return errors


def run_publish_check(
    run_dir: Path,
    *,
    live_dir: Path | None = None,
    filings_dir: Path | None = None,
    out_path: Path | None = None,
    now: datetime | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Build snapshot payload, run fail-closed checks, and write JSON only when valid."""
    payload = build_publish_payload(
        run_dir,
        live_dir=live_dir,
        filings_dir=filings_dir,
        generated_at=now,
    )
    errors = verify_snapshot(payload, now=now)
    payload["verification"] = {"ok": not errors, "errors": errors}
    if not errors and out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n")
    return payload, errors
