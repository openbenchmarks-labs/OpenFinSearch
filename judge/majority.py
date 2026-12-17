"""Grading twice, with a tiebreak: the board's final grade is the majority of up to three gradings.

  grading 1  the run's own verdict, in results.jsonl (finsearch run).
  grading 2  every answer graded again by the same judge (finsearch grade <run> --grading 2).
  grading 3  only the answers where gradings 1 and 2 disagree (finsearch grade <run> --grading 3): the tiebreak.

Gradings 2 and 3 are appended, one line per judge call, to <run>/gradings/g2.jsonl and g3.jsonl, so a stopped pass
continues where it left off and results.jsonl is never rewritten. A judge call that fails is written with its
judge_error and tried again on the next pass.

`finsearch majority <run> <out>` then writes a new run directory: results.jsonl with correct = the majority (two
agreeing gradings, or two of three), correct_g1/g2/g3 and reason_g1/g2/g3 kept, judge tokens and cost summed over
every grading; the manifest (noting the method), the gradings folder and the summary.
"""

from __future__ import annotations

import json
import shutil
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .answer_judge import FILINGS_RULES, JUDGE_MODEL, judge, judge_client
from .board_summary import read_rows, write_summary

FILINGS_TASK = "live-filings"


def key(r: dict) -> tuple[str, str, int]:
    return r["question_id"], r["vendor"], r.get("repeat", 0)


def _valid_verdict(v: Any) -> bool:
    return (isinstance(v, dict) and not v.get("judge_error") and "question_id" in v and "vendor" in v
            and isinstance(v.get("correct"), bool))


def load_grading(run_dir: Path, n: int) -> dict[tuple[str, str, int], dict]:
    """Grading n's verdicts by (question, vendor, repeat); failed judge calls, corrupt JSON lines and malformed
    records (no boolean correct) are left out, so the next grading pass grades them again."""
    path = run_dir / "gradings" / f"g{n}.jsonl"
    out: dict = {}
    bad = 0
    if path.exists():
        with open(path) as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    v = json.loads(line)
                except json.JSONDecodeError:
                    bad += 1
                    continue
                if not _valid_verdict(v):
                    if not (isinstance(v, dict) and v.get("judge_error")):
                        bad += 1
                    continue
                out[key(v)] = v
    if bad:
        print(f"grading {n}: ignored {bad} malformed record(s) in {path}; they are graded again on the next pass",
              file=sys.stderr)
    return out


def to_grade(rows: list[dict], grading: int, g2: dict, done: dict) -> list[dict]:
    """Rows grading 2 or 3 still has to grade."""
    if grading == 2:
        return [r for r in rows if key(r) not in done]
    return [r for r in rows if bool(r["correct"]) != g2[key(r)]["correct"] and key(r) not in done]


def grade_extra(run_dir: Path, questions: list[dict], *, grading: int, concurrency: int = 16) -> int:
    """Run grading 2 or 3 over a run, with the judge model and rules the run was graded with. Returns the number of
    judge calls that failed (run the same command again to retry them)."""
    from harness import config

    m = json.loads((run_dir / "manifest.json").read_text())
    model = m.get("judge") or JUDGE_MODEL
    rules = FILINGS_RULES if m.get("task") == FILINGS_TASK else ""
    rows = read_rows(run_dir)
    if bad := [r for r in rows if r.get("judge_error")]:
        raise SystemExit(f"{len(bad)} rows have no grading 1 (judge_error); run `finsearch rejudge {run_dir}` first")
    g2 = load_grading(run_dir, 2)
    if grading == 3 and (missing := [r for r in rows if key(r) not in g2]):
        raise SystemExit(f"grading 2 is missing {len(missing)} rows; finish it first")
    todo = to_grade(rows, grading, g2, load_grading(run_dir, grading))
    qs = {q["id"]: q for q in questions}
    if missing_q := sorted({r["question_id"] for r in todo} - set(qs)):
        raise SystemExit(f"questions not in the loaded dataset: {missing_q}")
    for r in todo:
        if (r.get("reference_answer") or "").strip() != qs[r["question_id"]]["answer"].strip():
            raise SystemExit(f"{r['question_id']}: the run's answer key differs from the dataset's; "
                             f"re-grade it with `finsearch rejudge {run_dir} --ids {r['question_id']}` first")
    print(f"grading {grading}: {len(todo)} to grade with {model}")
    if not todo:
        return 0
    (run_dir / "gradings").mkdir(exist_ok=True)
    grader = judge_client(model)
    lock = threading.Lock()
    stats = Counter()

    def one(r: dict) -> None:
        try:
            got = judge(grader, qs[r["question_id"]], r["answer"], model=model, extra_rules=rules)
            if not got.get("judge_error") and not isinstance(got.get("correct"), bool):
                got = {"judge_error": "malformed judge response: missing boolean correct"}
        except Exception as exc:  # noqa: BLE001 - written as failed, graded again on the next pass
            got = {"judge_error": f"{type(exc).__name__}: {exc}"[:500]}
        rec = {"question_id": r["question_id"], "vendor": r["vendor"], "repeat": r.get("repeat", 0), **got}
        if not got.get("judge_error"):
            rec["judge_cost_usd"] = round(config.llm_cost(model, got.get("judge_input_tokens") or 0, 0,
                                                          got.get("judge_output_tokens") or 0), 6)
        with lock, open(run_dir / "gradings" / f"g{grading}.jsonl", "a") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stats["failed" if got.get("judge_error") else "agree" if got["correct"] == bool(r["correct"]) else "differ"] += 1

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(one, todo))
    print(f"grading {grading}: {stats['agree']} agree with grading 1, {stats['differ']} differ, {stats['failed']} failed")
    return stats["failed"]


def _verdict(verdict: Any, grading: int, k: tuple[str, str, int]) -> bool:
    value = verdict.get("correct") if isinstance(verdict, dict) else None
    if not isinstance(value, bool):
        raise SystemExit(f"grading {grading} verdict for {k} is malformed (no boolean correct); "
                         f"run `finsearch grade --grading {grading}` again")
    return value


def majority_rows(rows: list[dict], g2: dict, g3: dict) -> list[dict]:
    """Each row with correct = the majority of its gradings, the separate verdicts kept, judge use summed."""
    out = []
    for r in rows:
        r = dict(r)
        k = key(r)
        if k not in g2:
            raise SystemExit(f"grading 2 is missing {k}; run `finsearch grade --grading 2` first")
        c1, c2 = bool(r["correct"]), _verdict(g2[k], 2, k)
        extra = [g2[k]]
        if c1 != c2:
            if k not in g3:
                raise SystemExit(f"grading 3 is missing {k} (not run, failed, or malformed); "
                                 f"run `finsearch grade --grading 3` first")
            _verdict(g3[k], 3, k)
            extra.append(g3[k])
        votes = [c1] + [bool(g["correct"]) for g in extra]
        r.update(correct=sum(votes) * 2 > len(votes), correct_g1=c1, correct_g2=c2,
                 correct_g3=votes[2] if len(votes) == 3 else None, reason_g1=r.get("reason"),
                 reason_g2=g2[k].get("reason"), reason_g3=g3[k].get("reason") if len(votes) == 3 else None)
        for f in ("judge_input_tokens", "judge_output_tokens", "judge_cost_usd"):
            r[f] = round((r.get(f) or 0) + sum(g.get(f) or 0 for g in extra), 6)
        out.append(r)
    return out


def finalize(run_dir: Path, out_dir: Path) -> Path:
    """Write the majority-graded run to out_dir (a new directory) and its summary."""
    final = majority_rows(read_rows(run_dir), load_grading(run_dir, 2), load_grading(run_dir, 3))
    out_dir.mkdir(parents=True, exist_ok=False)
    with open(out_dir / "results.jsonl", "w") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in final)
    m = json.loads((run_dir / "manifest.json").read_text())
    m["grading"] = ("every answer graded twice, a third time only where the first two disagree; "
                    "correct = majority (correct_g1/g2/g3 kept)")
    m["graded_from"] = str(run_dir)
    (out_dir / "manifest.json").write_text(json.dumps(m, indent=2))
    shutil.copytree(run_dir / "gradings", out_dir / "gradings")
    split = Counter(r["vendor"] for r in final if r["correct_g3"] is not None)
    print(f"{len(final)} answers; {sum(split.values())} split between gradings 1 and 2, settled by grading 3")
    return write_summary(out_dir)
