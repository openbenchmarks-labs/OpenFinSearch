"""Latency pass: each vendor on its own, one call in flight at a time.

The vendors run one after another, never side by side, and each answers one question at a time, so exactly one of
our calls (model or search) is in flight at any moment and no vendor's time includes our own load. Each vendor is a
normal run (runner.run) with concurrency 1, an untimed warm-up search first and no grading, written to
<out>/<vendor>/. latency.md then reports, per vendor and task, three true medians:

- search latency per call: searches[].latency_ms of the calls that returned, without our connection setup;
- latency per model turn: turn_llm_ms, without rate-limit backoff;
- task time per question: wall_ms (model time plus, per turn, the slowest search), on answers that finished.

Running the pass again with the same --out continues it: finished (question, vendor) pairs are skipped.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from judge.board_summary import read_rows

from . import runner

TASK_ORDER = ("historical-lookup", "multi-hop-lookup")


def run_pass(questions: list[dict], vendor_keys: list[str], *, out_dir: Path, mode: str, today: str,
             data_label: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "latency_manifest.json").write_text(json.dumps({
        "data": data_label, "vendors": vendor_keys, "mode": mode, "today_in_prompt": today,
        "question_ids": [q["id"] for q in questions], "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }, indent=2))
    for v in vendor_keys:
        print(f"== {v}", flush=True)
        runner.run(questions, [v], out_dir=out_dir / v, repeats=1, mode=mode, today=today, data_label=data_label,
                   single_concurrency=1, multi_concurrency=1, grade=False, one_pool=True)
    path = write_latency(out_dir, vendor_keys)
    print(f"latency: {path}")
    return path


def _median_ms(xs: list[float]) -> str:
    return f"{statistics.median(xs) / 1000:.2f} s" if xs else "—"


def latency_rows(rows: list[dict]) -> dict[str, dict[str, list[float]]]:
    """Per task: the search call, model turn and task times that go into the medians."""
    out: dict[str, dict[str, list[float]]] = {}
    for r in rows:
        t = out.setdefault(r.get("task") or r.get("search_class") or "all", {"search": [], "turn": [], "task": []})
        t["search"] += [s["latency_ms"] for s in r.get("searches") or [] if s.get("status") == "ok"]
        t["turn"] += list(r.get("turn_llm_ms") or [])
        if r.get("finished"):
            t["task"].append(r["wall_ms"])
    return out


def write_latency(out_dir: Path, vendor_keys: list[str]) -> Path:
    per_vendor = {v: latency_rows(read_rows(out_dir / v)) for v in vendor_keys}
    tasks = [t for t in TASK_ORDER if any(t in d for d in per_vendor.values())]
    tasks += sorted({t for d in per_vendor.values() for t in d} - set(tasks))
    lines = ["# Finance search latency, one call in flight", "",
             "Each vendor ran on its own, one question at a time. True medians. Search latency is per call that "
             "returned, without our connection setup; model turn time leaves out rate-limit backoff; task time is "
             "per finished answer.", ""]
    for task in tasks:
        lines += [f"## {task}", "",
                  "| Vendor | Median search latency per call | Median latency per model turn | Median task time | "
                  "Search calls | Answers |", "|---|---|---|---|---|---|"]
        for v in vendor_keys:
            d = per_vendor[v].get(task, {"search": [], "turn": [], "task": []})
            lines.append(f"| {v} | {_median_ms(d['search'])} | {_median_ms(d['turn'])} | {_median_ms(d['task'])} | "
                         f"{len(d['search'])} | {len(d['task'])} |")
        lines.append("")
    path = out_dir / "latency.md"
    path.write_text("\n".join(lines))
    return path
