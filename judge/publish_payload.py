"""Point-in-time agent API payload builder for OpenFinSearch (`finsearch publish-check`).

Assembles finalized historical/multi-hop runs (`results.jsonl`, `manifest.json`, optional `tiers.json`)
together with optional weekday live close (`graded.jsonl` / `config.json`) and same-day SEC filings
(`results.jsonl`) directories into one schema-versioned CC-BY-4.0 JSON payload matching
Openbenchmarks' agent-facing `/api/benchmarks` contract.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from harness.live_collect import DEFAULT_OFFSETS, OURS

from .board_summary import answer_error_class, compute_summary, read_rows
from .tiers import task_outcomes, tiers

SCHEMA_VERSION = "1.0"
BENCHMARK_SLUG = "openfinsearch"
LICENSE = "CC-BY-4.0"
ATTRIBUTION = "Openbenchmarks (https://openbenchmarks.com)"
TOOLS_DIR = Path(__file__).resolve().parents[1] / "tools"
BENCHMARK_YAML = Path(__file__).resolve().parents[1] / "benchmark.yaml"


def load_benchmark_contract(path: Path = BENCHMARK_YAML) -> dict[str, Any]:
    """Read `refresh_days` and `not_measured_max` directly from `benchmark.yaml`."""
    if not path.exists():
        return {"refresh_days": 30, "not_measured_max": 0.1}
    raw = yaml.safe_load(path.read_text()) or {}
    order = raw.get("order") or {}
    return {
        "refresh_days": int(order.get("refresh_days", 30)),
        "not_measured_max": float(order.get("not_measured_max", 0.1)),
    }


def load_setup_prices(tools_dir: Path = TOOLS_DIR) -> dict[str, float | None]:
    """Map every configured setup key in `tools/<tool>.yaml` to its `pricing.list_usd`."""
    prices: dict[str, float | None] = {}
    if not tools_dir.exists():
        return prices
    for yml in sorted(tools_dir.glob("*.yaml")):
        spec = yaml.safe_load(yml.read_text()) or {}
        for key, setup in (spec.get("setups") or {}).items():
            pricing = setup.get("pricing") or {}
            val = pricing.get("list_usd")
            prices[str(key)] = float(val) if isinstance(val, (int, float)) else None
    return prices


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _summarize_live_closes(live_dir: Path | None) -> dict[str, Any] | None:
    """Summarize weekday closing-price windows (+5 s, +5 min, +1 h) from `graded.jsonl`."""
    if live_dir is None:
        return None
    cfg = _load_json(live_dir / "config.json") or {}
    graded = _read_jsonl(live_dir / "graded.jsonl")
    offsets = [int(x) for x in (cfg.get("offsets") or list(DEFAULT_OFFSETS))]
    by_vendor_offset: dict[tuple[str, int], list[bool]] = defaultdict(list)
    by_vendor_all: dict[str, list[bool]] = defaultdict(list)
    ours_by_vendor: dict[str, int] = defaultdict(int)
    total_by_vendor: dict[str, int] = defaultdict(int)
    present_offsets: set[int] = set()

    for row in graded:
        vendor = str(row["vendor"])
        off = int(row["offset_s"])
        present_offsets.add(off)
        total_by_vendor[vendor] += 1
        if row.get("error_class") in OURS or row.get("class") == "extract_failed":
            ours_by_vendor[vendor] += 1
            continue
        if not row.get("key_available", True):
            continue
        ok = bool(row.get("correct"))
        by_vendor_offset[(vendor, off)].append(ok)
        by_vendor_all[vendor].append(ok)

    vendors = sorted(set(total_by_vendor) | set(cfg.get("vendors") or []))
    rows_out = []
    for vendor in vendors:
        windows = {}
        for off in offsets:
            vals = by_vendor_offset.get((vendor, off), [])
            windows[f"+{off}s"] = round(sum(vals) / len(vals), 4) if vals else None
        all_vals = by_vendor_all.get(vendor, [])
        tot = total_by_vendor.get(vendor, 0)
        ours = ours_by_vendor.get(vendor, 0)
        rows_out.append({
            "setup": vendor,
            "accuracy": round(sum(all_vals) / len(all_vals), 4) if all_vals else None,
            "windows": windows,
            "n_graded": len(all_vals),
            "not_measured_rate": round(ours / tot, 4) if tot else 0.0,
        })
    rows_out.sort(key=lambda r: (-(r["accuracy"] if r["accuracy"] is not None else -1.0), r["setup"]))
    return {
        "trade_date": cfg.get("trade_date"),
        "expected_offsets_s": offsets,
        "present_offsets_s": sorted(present_offsets),
        "setups": rows_out,
    }


def _summarize_live_filings(filings_dir: Path | None) -> dict[str, Any] | None:
    """Summarize same-day SEC filings run (5:00 PM ET) by setup and filing-age band."""
    if filings_dir is None:
        return None
    manifest = _load_json(filings_dir / "manifest.json") or {}
    rows = read_rows(filings_dir)
    summary = compute_summary(rows)
    setups = []
    for cell in summary["cells"]:
        if cell["task"] != "live-filings":
            continue
        setups.append({
            "setup": cell["vendor"],
            "accuracy": None if cell["accuracy"] is None else round(cell["accuracy"], 4),
            "questions": cell["questions"],
            "n_runs": cell["n_runs"],
            "errors_by_class": cell["errors_by_class"],
        })
    setups.sort(key=lambda r: (-(r["accuracy"] if r["accuracy"] is not None else -1.0), r["setup"]))
    return {
        "started": manifest.get("started"),
        "judge": manifest.get("judge"),
        "setups": setups,
        "age_bands": summary["age"],
    }


def build_publish_payload(
    run_dir: Path,
    *,
    live_dir: Path | None = None,
    filings_dir: Path | None = None,
    generated_at: datetime | None = None,
) -> dict[str, Any]:
    """Build a versioned point-in-time snapshot dict ready for `/api/benchmarks`."""
    rows = read_rows(run_dir)
    if not rows:
        raise ValueError(f"missing or empty results.jsonl in {run_dir}")

    manifest = _load_json(run_dir / "manifest.json") or {}
    summary = compute_summary(rows)
    tier_map = _load_json(run_dir / "tiers.json")
    if tier_map is None:
        tier_map = {task: tiers(by_tool) for task, by_tool in sorted(task_outcomes(rows).items())}

    costs: dict[str, dict[str, float]] = {}
    for (vendor, kind), usd in sorted(summary["cost"].items()):
        c = costs.setdefault(vendor, {"llm": 0.0, "judge": 0.0, "vendor_api": 0.0, "total": 0.0})
        c[kind] = round(usd, 6)
        c["total"] = round(c["llm"] + c["judge"] + c["vendor_api"], 6)

    usage = {u["vendor"]: u for u in summary["usage"]}
    total_rows_by_cell: dict[tuple[str, str], int] = defaultdict(int)
    unmeasured_by_cell: dict[tuple[str, str], int] = defaultdict(int)
    for r in rows:
        err = answer_error_class(r)
        is_unmeasured = bool(r.get("judge_error")) or (err in OURS)
        for t in (r["task"], "all"):
            total_rows_by_cell[(t, r["vendor"])] += 1
            if is_unmeasured:
                unmeasured_by_cell[(t, r["vendor"])] += 1

    boards: dict[str, list[dict[str, Any]]] = {}
    for cell in summary["cells"]:
        task, vendor = cell["task"], cell["vendor"]
        t_info = (tier_map.get(task) or {}).get(vendor) or {}
        u = usage.get(vendor) or {}
        tot = total_rows_by_cell[(task, vendor)]
        unm = unmeasured_by_cell[(task, vendor)]
        boards.setdefault(task, []).append({
            "setup": vendor,
            "tier": t_info.get("tier"),
            "vs_leader": t_info.get("vs_leader"),
            "questions": cell["questions"],
            "repeats": cell["repeats"],
            "n_runs": cell["n_runs"],
            "accuracy": None if cell["accuracy"] is None else round(cell["accuracy"], 4),
            "sd": None if cell["sd"] is None else round(cell["sd"], 4),
            "ci_95": None if cell["ci"] is None else round(cell["ci"], 4),
            "flip_rate": None if cell["flip"] is None else round(cell["flip"], 4),
            "not_measured_rate": round(unm / tot, 4) if tot else 0.0,
            "errors_by_class": cell["errors_by_class"],
            "search_ms_median": u.get("search_ms_median"),
            "search_ms_p95": u.get("search_ms_p95"),
            "task_cost_usd": costs.get(vendor, {"llm": 0.0, "judge": 0.0, "vendor_api": 0.0, "total": 0.0}),
        })

    for task, items in boards.items():
        items.sort(
            key=lambda x: (
                x["tier"] if x["tier"] is not None else 999,
                -(x["accuracy"] if x["accuracy"] is not None else -1.0),
                x["setup"],
            )
        )

    stamp = (generated_at or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat()
    return {
        "schema_version": SCHEMA_VERSION,
        "benchmark": BENCHMARK_SLUG,
        "dataset": manifest.get("data"),
        "license": LICENSE,
        "attribution": ATTRIBUTION,
        "generated_at": stamp,
        "run": {
            "source_dir": str(run_dir),
            "started": manifest.get("started"),
            "mode": manifest.get("mode"),
            "model": manifest.get("model"),
            "judge": manifest.get("judge"),
            "grading": manifest.get("grading"),
            "today_in_prompt": manifest.get("today_in_prompt"),
        },
        "boards": boards,
        "live": {
            "closing_prices": _summarize_live_closes(live_dir),
            "same_day_filings": _summarize_live_filings(filings_dir),
        },
    }
