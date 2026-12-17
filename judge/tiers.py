"""Tiers per task: which tools can't be told apart from the leader, by a paired test.

The tier leader is the most accurate tool not yet placed. Each other tool is compared with it by an exact McNemar
test over the answers both gave (same question, same repeat), and the p-values are Holm-adjusted across those
comparisons. A tool whose adjusted p is 0.05 or more joins the leader's tier; the rest go on to the next tier, led by
the most accurate of them. Accuracy and the answers counted follow board_summary: failed grading and failures on our
side are left out, an answer whose every search failed on the tool's side counts as wrong.

Run it on the final (majority-graded) run: finsearch tiers <run>  ->  <run>/tiers.json
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

from harness.live_collect import OURS

from .board_summary import _correct, answer_error_class, read_rows

ALPHA = 0.05


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p from the discordant pairs: b (leader right, other wrong), c (the reverse)."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def holm(ps: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = running
    return out


def tiers(outcomes: dict[str, dict[tuple, bool]]) -> dict[str, dict]:
    """outcomes: tool -> {(question, repeat): correct}. Returns tool -> {tier, acc, vs_leader}, most accurate first;
    vs_leader is (leader, Holm-adjusted p, b, c) for a tool that joined a leader's tier, else None."""
    acc = {v: sum(o.values()) / len(o) for v, o in outcomes.items() if o}
    # Break accuracy ties by tool name so the same answers always give the same tiers, whatever the input order.
    left = sorted(acc, key=lambda v: (-acc[v], v))
    placed: dict[str, dict] = {}
    tier = 0
    while left:
        tier += 1
        lead = left.pop(0)
        placed[lead] = {"tier": tier, "acc": round(acc[lead] * 100, 1), "vs_leader": None}
        a = outcomes[lead]
        tests = []
        for v in left:
            b_out = outcomes[v]
            both = a.keys() & b_out.keys()
            b = sum(1 for k in both if a[k] and not b_out[k])
            c = sum(1 for k in both if not a[k] and b_out[k])
            tests.append((v, mcnemar(b, c), b, c))
        for (v, _p, b, c), adj in zip(tests, holm([t[1] for t in tests])):
            if adj >= ALPHA:
                left.remove(v)
                placed[v] = {"tier": tier, "acc": round(acc[v] * 100, 1), "vs_leader": (lead, round(adj, 4), b, c)}
    return dict(sorted(placed.items(), key=lambda kv: (-kv[1]["acc"], kv[0])))


def task_outcomes(rows: list[dict]) -> dict[str, dict[str, dict[tuple, bool]]]:
    """task -> tool -> {(question, repeat): counted verdict}, over the answers the board counts."""
    out: dict = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if r.get("judge_error") or answer_error_class(r) in OURS:
            continue
        out[r["task"]][r["vendor"]][(r["question_id"], r.get("repeat", 0))] = _correct(r)
    return out


def write_tiers(run_dir: Path) -> Path:
    result = {task: tiers(by_tool) for task, by_tool in sorted(task_outcomes(read_rows(run_dir)).items())}
    path = run_dir / "tiers.json"
    path.write_text(json.dumps(result, indent=1))
    return path
