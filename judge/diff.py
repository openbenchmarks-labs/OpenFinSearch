"""Compare two saved run directories (`runs/<old>` vs `runs/<new>`) offline.

Reads `manifest.json` and `results.jsonl` from each run directory to report:
- manifest parity (`data`, `judge`, `model`, `mode`)
- paired per-question majority pass/fail shifts with an exact McNemar p-value
- repeat instability, `judge_served_model` fallbacks, `errors_by_class`, cost,
  and `ok`-only search/wall latency deltas.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from harness.live_collect import ERROR_CLASSES, OURS

from .board_summary import _correct, _pct, answer_error_class
from .tiers import mcnemar

MANIFEST_KEYS = ("data", "judge", "model", "mode", "task")


def _load_manifest(run_dir: Path) -> dict[str, Any]:
    if not run_dir.is_dir():
        raise SystemExit(f"error: run directory not found: {run_dir}")
    path = run_dir / "manifest.json"
    if not path.is_file():
        raise SystemExit(f"error: missing {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"error: {path}: malformed JSON ({exc.msg})") from exc
    if not isinstance(data, dict):
        raise SystemExit(f"error: {path}: expected JSON object")
    return data


def _load_results(run_dir: Path) -> list[dict[str, Any]]:
    path = run_dir / "results.jsonl"
    if not path.is_file():
        raise SystemExit(f"error: missing {path}")
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"error: {path}:{lineno}: malformed JSONL ({exc.msg})") from exc
        if not isinstance(row, dict):
            raise SystemExit(f"error: {path}:{lineno}: expected JSON object")
        rows.append(row)
    return rows


def _group_outcomes(rows: list[dict[str, Any]]) -> tuple[dict, dict, dict, dict, dict]:
    by_q: dict = defaultdict(lambda: defaultdict(list))
    raw_rows: dict = defaultdict(list)
    errors: dict = defaultdict(Counter)
    fallbacks: dict = defaultdict(int)
    for r in rows:
        cell = (r["task"], r["vendor"])
        raw_rows[cell].append(r)
        cls = answer_error_class(r)
        if cls:
            errors[cell][cls] += 1
        if r.get("judge_error") or cls in OURS:
            continue
        by_q[cell][r["question_id"]].append(_correct(r))
        if r.get("judge_model") and r.get("judge_served_model") and r["judge_served_model"] != r["judge_model"]:
            fallbacks[cell] += 1

    items = {
        cell: {q: 2 * sum(vs) > len(vs) for q, vs in qs.items()}
        for cell, qs in by_q.items()
    }
    mixed = {
        cell: sorted(q for q, vs in qs.items() if len(set(vs)) > 1)
        for cell, qs in by_q.items()
    }
    return items, mixed, errors, fallbacks, raw_rows


def _runtime_stats(rows: list[dict[str, Any]], errors: Counter, fallback_count: int) -> dict[str, Any]:
    calls = [c for r in rows for c in (r.get("searches") or [])]
    ok_ms = [c["latency_ms"] for c in calls if c.get("status") == "ok" and isinstance(c.get("latency_ms"), (int, float))]
    walls = [r["wall_ms"] for r in rows if isinstance(r.get("wall_ms"), (int, float)) and answer_error_class(r) not in OURS]
    costs = [
        float(r.get("llm_cost_usd") or 0) + float(r.get("judge_cost_usd") or 0) + float(r.get("vendor_cost_usd") or 0)
        for r in rows
    ]
    return {
        "answers": len(rows),
        "errors_by_class": {k: errors[k] for k in ERROR_CLASSES},
        "judge_fallbacks": fallback_count,
        "mean_cost_usd": round(sum(costs) / len(costs), 4) if costs else None,
        "search_ms_median": _pct(ok_ms, 0.5),
        "search_ms_p95": _pct(ok_ms, 0.95),
        "wall_ms_median": _pct(walls, 0.5),
    }


def diff_runs(old_dir: Path, new_dir: Path) -> dict[str, Any]:
    """Compare two OpenFinSearch run folders offline."""
    old_m = _load_manifest(old_dir)
    new_m = _load_manifest(new_dir)
    old_rows = _load_results(old_dir)
    new_rows = _load_results(new_dir)

    old_items, old_mixed, old_err, old_fb, old_raw = _group_outcomes(old_rows)
    new_items, new_mixed, new_err, new_fb, new_raw = _group_outcomes(new_rows)
    all_cells = sorted(old_items.keys() | new_items.keys() | old_raw.keys() | new_raw.keys())

    manifest_diffs = {
        k: {"old": old_m.get(k), "new": new_m.get(k)}
        for k in MANIFEST_KEYS
        if old_m.get(k) != new_m.get(k)
    }

    cells_out = []
    for task, vendor in all_cells:
        o_map = old_items.get((task, vendor), {})
        n_map = new_items.get((task, vendor), {})
        shared = sorted(o_map.keys() & n_map.keys())
        regressed = [q for q in shared if o_map[q] and not n_map[q]]
        improved = [q for q in shared if not o_map[q] and n_map[q]]
        paired_old = round(sum(o_map[q] for q in shared) / len(shared), 4) if shared else None
        paired_new = round(sum(n_map[q] for q in shared) / len(shared), 4) if shared else None
        delta = round(paired_new - paired_old, 4) if (paired_old is not None and paired_new is not None) else None
        p_val = round(mcnemar(len(regressed), len(improved)), 6) if shared else 1.0

        cells_out.append({
            "task": task,
            "vendor": vendor,
            "compared_questions": len(shared),
            "paired_old_accuracy": paired_old,
            "paired_new_accuracy": paired_new,
            "delta": delta,
            "missing_in_old": sorted(n_map.keys() - o_map.keys()),
            "missing_in_new": sorted(o_map.keys() - n_map.keys()),
            "old_mixed_repeats": old_mixed.get((task, vendor), []),
            "new_mixed_repeats": new_mixed.get((task, vendor), []),
            "regressed": regressed,
            "improved": improved,
            "mcnemar_p": p_val,
            "old_runtime": _runtime_stats(old_raw.get((task, vendor), []), old_err[(task, vendor)], old_fb[(task, vendor)]),
            "new_runtime": _runtime_stats(new_raw.get((task, vendor), []), new_err[(task, vendor)], new_fb[(task, vendor)]),
        })

    return {
        "old_run": old_dir.name,
        "new_run": new_dir.name,
        "same_manifest": not manifest_diffs,
        "manifest_diffs": manifest_diffs,
        "cells": cells_out,
    }


def format_report(report: dict[str, Any]) -> str:
    lines = [f"FinSearch diff: {report['old_run']} -> {report['new_run']} (same_manifest={report['same_manifest']})"]
    if report["manifest_diffs"]:
        lines.append(f"Manifest diffs: {json.dumps(report['manifest_diffs'])}")
    lines.append(
        f"{'Task':<20} {'Vendor':<16} {'Old':>7} {'New':>7} {'Delta':>8} {'Pairs':>6} {'Flips (-/+)':>12} {'p':>9} {'Search ms':>15}"
    )
    for c in report["cells"]:
        old_s = "-" if c["paired_old_accuracy"] is None else f"{c['paired_old_accuracy']:.1%}"
        new_s = "-" if c["paired_new_accuracy"] is None else f"{c['paired_new_accuracy']:.1%}"
        delta_s = "-" if c["delta"] is None else f"{c['delta']:+.1%}"
        flips = f"-{len(c['regressed'])}/+{len(c['improved'])}"
        o_ms = c["old_runtime"]["search_ms_median"]
        n_ms = c["new_runtime"]["search_ms_median"]
        ms_s = f"{o_ms if o_ms is not None else '-'}->{n_ms if n_ms is not None else '-'}"
        lines.append(
            f"{c['task']:<20} {c['vendor']:<16} {old_s:>7} {new_s:>7} {delta_s:>8} "
            f"{c['compared_questions']:>6} {flips:>12} {c['mcnemar_p']:>9.4f} {ms_s:>15}"
        )
    return "\n".join(lines)
