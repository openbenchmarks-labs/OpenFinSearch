"""Per-vendor failure diagnostics and counterfactual McNemar tier-lift from results.jsonl.

Run it on any graded run: finsearch diagnose runs/<stamp>-final --vendor tavily
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from harness.live_collect import OURS

from .answer_judge import FAILURE_MODES
from .board_summary import _correct, answer_error_class, read_rows
from .tiers import tiers


def classify_failure(row: dict[str, Any]) -> str:
    """Return the failure mode for one failed graded row."""
    if answer_error_class(row) == "vendor" or row.get("vendor_error"):
        return "vendor_error"
    mode = row.get("failure_mode")
    return str(mode) if mode in FAILURE_MODES else "unclassified"


def diagnose_vendor(rows: list[dict[str, Any]], vendor: str) -> dict[str, Any]:
    """Group failures by cause and compute projected accuracy and tier gain if fixed."""
    graded = [r for r in rows if not r.get("judge_error") and answer_error_class(r) not in OURS]
    v_rows = [r for r in graded if r["vendor"] == vendor]
    if not v_rows:
        raise ValueError(f"vendor {vendor!r} not found in graded rows")

    outcomes: dict[str, dict[tuple, bool]] = defaultdict(dict)
    for r in graded:
        outcomes[r["vendor"]][(r["task"], r["question_id"], r.get("repeat", 0))] = _correct(r)
    base = tiers(outcomes)[vendor]
    cur_tier, cur_acc = base["tier"], base["acc"]

    counts: Counter[str] = Counter()
    by_mode: dict[str, set[tuple]] = defaultdict(set)
    for r in v_rows:
        if not _correct(r):
            mode = classify_failure(r)
            counts[mode] += 1
            by_mode[mode].add((r["task"], r["question_id"], r.get("repeat", 0)))

    n_fail = sum(counts.values())
    clusters = []
    for mode, count in counts.most_common():
        sim = {v: dict(o) for v, o in outcomes.items()}
        for k in by_mode[mode]:
            sim[vendor][k] = True
        st = tiers(sim)[vendor]
        clusters.append({
            "mode": mode, "count": count, "share": round(count / n_fail * 100, 1) if n_fail else 0.0,
            "projected_acc": st["acc"], "lift_pts": round(st["acc"] - cur_acc, 1),
            "projected_tier": st["tier"], "tier_gain": cur_tier - st["tier"],
        })
    return {"vendor": vendor, "runs": len(v_rows), "failed": n_fail, "acc": cur_acc, "tier": cur_tier, "clusters": clusters}


def write_diagnostics(run_dir: Path, vendor: str) -> Path:
    d = diagnose_vendor(read_rows(run_dir), vendor)
    lines = [
        f"# Diagnostics: `{vendor}` ({d['acc']:.1f}%, Tier {d['tier']}, {d['failed']}/{d['runs']} failed)",
        "",
        "| Mode | Failed | Share | If fixed | Projected tier |",
        "|---|---:|---:|---:|---|",
    ] + [
        f"| `{c['mode']}` | {c['count']} | {c['share']:.1f}% | {c['projected_acc']:.1f}% (+{c['lift_pts']:.1f}) | Tier {c['projected_tier']} (+{c['tier_gain']}) |"
        for c in d["clusters"]
    ]
    safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", vendor)
    (run_dir / f"diagnostics_{safe}.json").write_text(json.dumps(d, indent=1), encoding="utf-8")
    md_path = run_dir / f"diagnostics_{safe}.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path
