"""Running the benchmark: every (question, vendor, repeat) once, graded as it finishes.

Each row of runs/<stamp>/results.jsonl holds the question, every search call and its results, any fetched
pages, the answer, the verdict, tokens and costs. A run can be resumed: finished rows are skipped. With retry_vendor_errors, answers whose every search call failed
are run again: the old rows are backed up, then replaced.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from judge.answer_judge import JUDGE_EFFORT, JUDGE_MODEL, judge, judge_client, needs_api_key
from judge.board_summary import read_rows, write_summary

from . import adapters, config
from . import agent as agent_mod
from .agent import BASELINES, over_search_budget, run_agent
from .live_collect import limit_for
from .model_client import agent_client


def check_env(vendor_keys: list[str], grade: bool = True) -> None:
    judge_keys = ["ANTHROPIC_API_KEY"] if grade and needs_api_key() else []
    apis = [v for v in vendor_keys if v not in BASELINES]   # the model baselines need only the model's key
    missing = [k for k in ["OPENAI_API_KEY", *judge_keys, *adapters.required_env(apis)]
               if not os.environ.get(k, "").strip()]
    if missing:
        raise SystemExit(f"missing environment variables: {', '.join(missing)} (see .env.example)")


def warm_up(vendor_keys: list[str]) -> None:
    """One untimed search per vendor before a run, so each host's connection is open before the first timed call.
    Failures are printed, not raised: timed calls leave connection setup out either way."""
    for v in vendor_keys:
        if v in BASELINES:
            continue
        call = adapters.search(v, config.WARM_UP_QUERY, max_results=1)
        if call.status != "ok":
            print(f"warm-up {v}: {call.error or call.status}"[:300])


def done_runs(out_dir: Path, retry_vendor_errors: bool = False) -> set[tuple[str, str, int]]:
    """(question, vendor, repeat) already in results.jsonl. With retry_vendor_errors, rows whose every search call
    failed are dropped from the file first (after a backup), so they run again."""
    rows = read_rows(out_dir)
    if retry_vendor_errors:
        retry = [r for r in rows if r.get("vendor_error")]
        if retry:
            backup = out_dir / f"results.before_vendor_retry_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
            backup.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows))
            rows = [r for r in rows if not r.get("vendor_error")]
            (out_dir / "results.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows))
            print(f"retrying {len(retry)} answers whose every search failed (backup: {backup.name})")
    return {(r["question_id"], r["vendor"], r.get("repeat", 0)) for r in rows}


def run(questions: list[dict], vendor_keys: list[str], *, out_dir: Path, repeats: int, mode: str, today: str,
        data_label: str, single_concurrency: int = 64, multi_concurrency: int = 32,
        retry_vendor_errors: bool = False, warm: bool = True, grade: bool = True, model: str = "") -> Path:
    """grade=False (latency runs) skips the judge: rows carry judge_error 'not graded' and `rejudge` grades them later.
    model: one agent model for every question (config.MODEL_EFFORT), as the model baselines run."""
    setup = config.class_setup(mode, model)
    manifest_path = out_dir / "manifest.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    done = done_runs(out_dir, retry_vendor_errors)

    # In search_fetch mode a vendor without a native fetch can't do multi-hop on equal terms: single only.
    no_fetch = ({v for v in vendor_keys if v not in BASELINES and not adapters.get(v).native_fetch}
                if mode == "search_fetch" else set())
    jobs = [(q, v, rep) for rep in range(repeats) for q in questions for v in vendor_keys
            if (q["id"], v, rep) not in done and not (q["search"] == "multi" and v in no_fetch)]
    if not manifest_path.exists():
        manifest_path.write_text(json.dumps({
            "data": data_label, "vendors": vendor_keys, "repeats": repeats, "today_in_prompt": today, "mode": mode, "model": model,
            "class_setup": setup, "judge": JUDGE_MODEL, "judge_effort": JUDGE_EFFORT,
            "prices_usd_per_m": config.PRICES, "question_ids": [q["id"] for q in questions],
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }, indent=2))
    if no_fetch:
        print(f"historical lookup only (no native fetch): {', '.join(sorted(no_fetch))}")
    print(f"mode={mode}: " + "; ".join(f"{c} {s['searches']} search(es) + {s['fetches']} fetch(es) on {s['model']} "
                                         f"({s['effort']})" for c, s in setup.items()))
    print(f"{len(questions)} questions x {len(vendor_keys)} vendors x {repeats} repeats -> {len(jobs)} runs to do "
          f"({len(done)} done) -> {out_dir}", flush=True)

    model_client, grader = agent_client(), (judge_client() if grade else None)
    lock = threading.Lock()
    # Pace searches to each tool's live_limit, so our own load doesn't cause 429s.
    limits = {v: limit_for(v) for v in vendor_keys if v not in BASELINES and adapters.get(v).live_limit}
    if jobs and warm:
        warm_up(sorted({job[1] for job in jobs}))

    def work(job):
        q, vendor, rep = job
        s = setup[q["search"]]
        result = run_agent(q["id"], q["question"], client=model_client, vendor=vendor, config=s["config"],
                           max_searches=s["searches"], max_fetches=s["fetches"], model=s["model"],
                           today=today, effort=s["effort"], limit=limits.get(vendor))
        row = result.to_dict()
        row.update({"repeat": rep, "reasoning_effort": s["effort"], "search_class": q["search"], "task": q["task"],
                    "area": q.get("area", ""), "question": q["question"], "reference_answer": q["answer"],
                    "tolerance": q.get("tolerance", "")})
        row["over_budget"] = over_search_budget(row)   # native search past its budget: recorded, graded as is
        try:
            if not grade:
                raise RuntimeError("not graded (--no-judge)")
            row.update(judge(grader, q, result.answer))
        except Exception as exc:  # noqa: BLE001 - keep the paid agent run; re-grade later with `rejudge`
            row.update({"correct": False, "reason": "", "judge_error": f"{type(exc).__name__}: {exc}"[:500]})
        row["llm_cost_usd"] = round(config.llm_cost(s["price_model"], row["input_tokens"],
                                                    row.get("cached_input_tokens", 0), row["output_tokens"]), 6)
        row["judge_cost_usd"] = round(config.llm_cost(JUDGE_MODEL, row.get("judge_input_tokens") or 0, 0,
                                               row.get("judge_output_tokens") or 0), 6)
        return row

    errors = judge_fails = 0
    spent = 0.0
    # One pool per class, so slow multi-hop jobs never hold threads the single-search jobs could use.
    pools = {"single": ThreadPoolExecutor(max_workers=single_concurrency),
             "multi": ThreadPoolExecutor(max_workers=multi_concurrency)}
    with pools["single"], pools["multi"]:
        futures = {pools[job[0]["search"]].submit(work, job): job for job in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            q, vendor, rep = futures[fut]
            try:
                row = fut.result()
            except Exception:  # noqa: BLE001 - the job is retried on resume
                errors += 1
                print(f"  [{i}/{len(jobs)}] {q['id']} {vendor} r{rep} ERROR\n{traceback.format_exc(limit=3)}",
                      file=sys.stderr)
                continue
            with lock, open(results_path, "a") as fh:
                fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            spent += row["llm_cost_usd"] + row["judge_cost_usd"] + (row.get("vendor_cost_usd") or 0)
            judge_fails += bool(row.get("judge_error"))
            verdict = "JUDGE FAILED" if row.get("judge_error") else ("correct" if row["correct"] else "wrong")
            print(f"  [{i}/{len(jobs)}] {q['id']} {vendor} r{rep}: {verdict} ({row['n_searches']}s/{row['n_fetches']}f, "
                  f"{row['wall_ms'] / 1000:.0f}s) | errors {errors}, judge fails {judge_fails}, "
                  f"model retries {sum(agent_mod.RETRY_COUNTS.values())}, spent ${spent:.2f}", flush=True)

    path = write_summary(out_dir)
    print(f"summary: {path}")
    if errors:
        print(f"{errors} runs failed; run again with --resume {out_dir} to retry them", file=sys.stderr)
    if judge_fails:
        print(f"{judge_fails} judge calls failed; re-grade with `finsearch rejudge {out_dir}`", file=sys.stderr)
    return out_dir


def rejudge(out_dir: Path, questions: list[dict], ids: set[str] | None = None, model: str = JUDGE_MODEL,
            extra_rules: str = "") -> None:
    """Re-grade rows whose judge call failed, or, with ids, every row of those questions against the current
    answer keys, with the judge model the run was graded by. Rows are rewritten in place after a backup. A row whose
    re-grade fails keeps its previous verdict and is marked judge_error again."""
    qs = {q["id"]: q for q in questions}
    rows = read_rows(out_dir)
    backup = out_dir / f"results.before_rejudge_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    backup.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows))
    grader = judge_client(model)
    todo = [r for r in rows if r.get("judge_error") or (ids and r["question_id"] in ids)]
    missing = sorted({r["question_id"] for r in todo} - set(qs))
    if missing:
        raise SystemExit(f"questions not in the loaded dataset: {missing}")

    def regrade(r):
        q = qs[r["question_id"]]
        try:
            got = judge(grader, q, r["answer"], model=model, extra_rules=extra_rules)
        except Exception as exc:  # noqa: BLE001 - keeps its old verdict, stays marked; run rejudge again
            r["judge_error"] = f"{type(exc).__name__}: {exc}"[:500]
            return
        r.pop("judge_error", None)
        r.update(got)
        r["reference_answer"], r["tolerance"] = q["answer"], q.get("tolerance", "")
        r["judge_cost_usd"] = round(config.llm_cost(model, r.get("judge_input_tokens") or 0, 0,
                                             r.get("judge_output_tokens") or 0), 6)

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(regrade, todo))
    (out_dir / "results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows))
    print(f"re-graded {sum(1 for r in todo if not r.get('judge_error'))} of {len(todo)} rows (backup: {backup.name})")
    print(f"summary: {write_summary(out_dir)}")
