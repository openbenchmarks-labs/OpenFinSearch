"""Failure-class-aware retry planner (`finsearch retry`).

Builds an exact, anti-laundering retry plan from `manifest.json` and `results.jsonl`:
- Queues missing `(question_id, vendor, repeat)` slots from an interrupted run.
- Queues rows whose every search failed on *our* side (`local`, `account`, `rate_limit` in `OURS`),
  leaving `vendor`-side failures (5xx, timeouts, resets, other 4xx) untouched so real vendor outages
  are never silently laundered into retries.
- Optionally queues rows carrying `judge_error` when `include_ungraded=True`, while skipping rows
  whose 2-pass / 3-pass majority grading (`correct_g1` and `correct_g2`, plus `correct_g3` when
  split) is already settled.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from harness.live_collect import OURS

from .board_summary import answer_error_class, read_rows

Slot = tuple[str, str, int]


def slot_key(row: dict[str, Any]) -> Slot:
    return (str(row["question_id"]), str(row["vendor"]), int(row.get("repeat", 0)))


def is_majority_settled(row: dict[str, Any]) -> bool:
    """True when dual grading (and tiebreak if g1 != g2) is already recorded on the row."""
    g1, g2 = row.get("correct_g1"), row.get("correct_g2")
    if g1 is None or g2 is None:
        return False
    if bool(g1) != bool(g2):
        return row.get("correct_g3") is not None
    return True


def build_retry_plan(
    run_dir: Path,
    *,
    include_ungraded: bool = False,
) -> dict[str, Any]:
    """Inspect `manifest.json` and `results.jsonl` and return a structured retry plan."""
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise ValueError(f"missing manifest.json in {run_dir}")
    manifest = json.loads(manifest_path.read_text())
    rows = read_rows(run_dir)

    latest_by_slot: dict[Slot, dict[str, Any]] = {}
    for row in rows:
        latest_by_slot[slot_key(row)] = row

    vendors = [str(v) for v in manifest.get("vendors") or []]
    question_ids = [str(q) for q in manifest.get("question_ids") or []]
    repeats = int(manifest.get("repeats", 1))
    expected_slots: list[Slot] = [
        (qid, vendor, rep)
        for rep in range(repeats)
        for qid in question_ids
        for vendor in vendors
    ]

    missing_slots: list[Slot] = []
    harness_retry_slots: list[Slot] = []
    ungraded_slots: list[Slot] = []
    skipped_vendor_failures: Counter[str] = Counter()
    settled_majority_skipped = 0

    for slot in expected_slots:
        row = latest_by_slot.get(slot)
        if row is None:
            missing_slots.append(slot)
            continue
        if is_majority_settled(row):
            settled_majority_skipped += 1
            continue
        err_cls = answer_error_class(row)
        if err_cls in OURS:
            harness_retry_slots.append(slot)
            continue
        if err_cls == "vendor":
            skipped_vendor_failures[slot[1]] += 1
            continue
        if include_ungraded and row.get("judge_error"):
            ungraded_slots.append(slot)

    expected_set = set(expected_slots)
    for slot, row in latest_by_slot.items():
        if slot in expected_set or is_majority_settled(row):
            continue
        err_cls = answer_error_class(row)
        if err_cls in OURS:
            harness_retry_slots.append(slot)
        elif err_cls == "vendor":
            skipped_vendor_failures[slot[1]] += 1
        elif include_ungraded and row.get("judge_error"):
            ungraded_slots.append(slot)

    rerun_slots = list(dict.fromkeys(missing_slots + harness_retry_slots))
    return {
        "run_dir": str(run_dir),
        "expected_slots": len(expected_slots),
        "missing_slots": missing_slots,
        "harness_retry_slots": harness_retry_slots,
        "rerun_slots": rerun_slots,
        "ungraded_slots": ungraded_slots,
        "skipped_vendor_failures": dict(sorted(skipped_vendor_failures.items())),
        "settled_majority_skipped": settled_majority_skipped,
    }


def prune_slots_for_rerun(run_dir: Path, slots: list[Slot]) -> Path | None:
    """Back up `results.jsonl` and drop only planned `slots` so runner appends fresh replacements once."""
    target = set(slots)
    if not target:
        return None
    results_path = run_dir / "results.jsonl"
    if not results_path.exists():
        return None
    rows = read_rows(run_dir)
    backup = run_dir / "results.before_selective_retry.jsonl"
    backup.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows))
    kept = [r for r in rows if slot_key(r) not in target]
    results_path.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in kept))
    return backup


def format_retry_plan(plan: dict[str, Any]) -> str:
    """Human- and agent-readable summary of planned retries and preserved vendor failures."""
    skipped_total = sum(plan["skipped_vendor_failures"].values())
    lines = [
        f"Retry plan for {plan['run_dir']}",
        f"  expected slots:           {plan['expected_slots']}",
        f"  missing slots (queued):   {len(plan['missing_slots'])}",
        f"  harness errors (queued):  {len(plan['harness_retry_slots'])}",
        f"  judge errors (queued):    {len(plan['ungraded_slots'])}",
        f"  vendor errors (kept):     {skipped_total}",
        f"  majority-settled skipped: {plan['settled_majority_skipped']}",
    ]
    if plan["skipped_vendor_failures"]:
        detail = ", ".join(f"{v}={n}" for v, n in plan["skipped_vendor_failures"].items())
        lines.append(f"  preserved vendor failures by tool: {detail}")
    return "\n".join(lines)
