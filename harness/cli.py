"""finsearch: run the finance search benchmark.

  finsearch vendors                                   list the search APIs and the key each needs
  finsearch run --vendors exa_lite,tavily             historical + multi-hop lookup, 3 repeats, graded
  finsearch run --vendors no_search,openai_web_search --model gpt-6.3-astra   model baselines
  finsearch run --resume runs/<stamp>                 continue a stopped run
  finsearch run --resume runs/<stamp> --retry-vendor-errors   also re-run answers whose every search failed
  finsearch retry runs/<stamp> [--dry-run] [--include-ungraded]   retry missing and harness-side failures only
  finsearch rejudge runs/<stamp> [--ids a,b]          re-grade failed judge calls (or given questions)
  finsearch summary runs/<stamp>                      rebuild summary.md from results.jsonl
  finsearch grade runs/<stamp> --grading 2            grade every answer again (3: only where gradings 1 and 2 disagree)
  finsearch majority runs/<stamp> runs/<stamp>-final  final grade = majority of the gradings
  finsearch tiers runs/<stamp>-final                  McNemar tiers per task
  finsearch latency --vendors exa_lite,tavily --ids a,b   each vendor on its own, one call in flight -> latency.md
  finsearch live-collect --date 2026-10-07 --vendors exa_lite
  finsearch live-grade runs/live/<stamp> --closes keys/   grade against the answer key
  finsearch live-filings --data live-lookup-filings.jsonl --vendors exa_lite,tavily   live filings, graded
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

from . import adapters, config
from .agent import BASELINES


def _vendor_list(raw: str) -> list[str]:
    keys = [v.strip() for v in raw.split(",") if v.strip()]
    for k in keys:
        if k not in BASELINES:
            adapters.get(k)
    return keys


def cmd_vendors(_args) -> None:
    for k, a in adapters.REGISTRY.items():
        have = all(os.environ.get(e) for e in a.env_keys)
        print(f"{k:22} {a.provider:26} fetch={'yes' if a.native_fetch else 'no ':3}  "
              f"${a.search_unit_cost_usd}/search  {', '.join(a.env_keys)}{'' if have else '  (key not set)'}")


def cmd_run(args) -> None:
    from .questions import load_questions
    from .runner import check_env, run

    if args.retry_vendor_errors and not args.resume:
        raise SystemExit("--retry-vendor-errors needs --resume")
    out_dir = Path(args.resume) if args.resume else Path(args.out) / time.strftime("%Y%m%d-%H%M%S")
    manifest = out_dir / "manifest.json"
    if args.resume and manifest.exists():          # a resumed run keeps its settings
        m = json.loads(manifest.read_text())
        args.data, args.vendors, args.repeats = m["data"], ",".join(m["vendors"]), m["repeats"]
        args.today, args.mode, args.ids = m["today_in_prompt"], m["mode"], ",".join(m["question_ids"])
        args.model = m.get("model", "")
    tasks = tuple(t for t in args.tasks.split(",") if t)
    questions = load_questions(args.data, tasks)
    if args.ids:
        wanted = set(args.ids.split(","))
        questions = [q for q in questions if q["id"] in wanted]
    if args.limit:
        questions = [q for cls in ("single", "multi") for q in [x for x in questions if x["search"] == cls][: args.limit]]
    keys = _vendor_list(args.vendors)
    check_env(keys, grade=not args.no_judge)
    run(questions, keys, out_dir=out_dir, repeats=args.repeats, mode=args.mode, today=args.today,
        data_label=args.data or f"hf:{config.DATASET_REPO}",
        single_concurrency=args.single_concurrency, multi_concurrency=args.multi_concurrency,
        retry_vendor_errors=args.retry_vendor_errors, warm=not args.no_warm_up, grade=not args.no_judge,
        model=args.model)


def cmd_latency(args) -> None:
    from .latency import run_pass, write_latency
    from .questions import load_questions
    from .runner import check_env

    out_dir = Path(args.out) if args.out else Path("runs/latency") / time.strftime("%Y%m%d-%H%M%S")
    keys = _vendor_list(args.vendors)
    if args.summary_only:
        print(write_latency(out_dir, keys).read_text())
        return
    questions = load_questions(args.data, tuple(t for t in args.tasks.split(",") if t))
    if args.ids:
        wanted = set(args.ids.split(","))
        questions = [q for q in questions if q["id"] in wanted]
    if not questions:
        raise SystemExit("no questions selected")
    check_env(keys, grade=False)
    run_pass(questions, keys, out_dir=out_dir, mode=args.mode, today=args.today,
             data_label=args.data or f"hf:{config.DATASET_REPO}")


def cmd_retry(args) -> None:
    from judge.retry_plan import build_retry_plan, format_retry_plan, prune_slots_for_rerun

    out_dir = Path(args.run_dir)
    plan = build_retry_plan(out_dir, include_ungraded=args.include_ungraded)
    if args.json:
        print(json.dumps(plan, indent=2))
    else:
        print(format_retry_plan(plan))
    if args.dry_run:
        return

    m = json.loads((out_dir / "manifest.json").read_text())
    if plan["rerun_slots"]:
        prune_slots_for_rerun(out_dir, plan["rerun_slots"])
        from .live_filings import TASK as LIVE_FILINGS
        from .questions import load_live_filings, load_questions
        from .runner import check_env, run

        wanted_ids = sorted({qid for qid, _, _ in plan["rerun_slots"]})
        wanted_vendors = sorted({v for _, v, _ in plan["rerun_slots"]})
        check_env(wanted_vendors, grade=True)
        data_src = args.data or m["data"]
        if m.get("task") == LIVE_FILINGS:
            from .live_filings import run as run_filings

            questions = [q for q in load_live_filings(data_src) if q["id"] in set(wanted_ids)]
            today = "" if m.get("today_in_prompt") == "send date (New York)" else m.get("today_in_prompt", "")
            run_filings(questions, wanted_vendors, out_dir=out_dir, data_label=data_src, today=today)
        else:
            questions = [q for q in load_questions(data_src) if q["id"] in set(wanted_ids)]
            run(
                questions,
                wanted_vendors,
                out_dir=out_dir,
                repeats=int(m.get("repeats", config.DEFAULT_REPEATS)),
                mode=m.get("mode", "search"),
                today=m.get("today_in_prompt", config.DEFAULT_TODAY),
                data_label=data_src,
                retry_vendor_errors=False,
                model=m.get("model", ""),
            )

    if args.include_ungraded and plan["ungraded_slots"]:
        from judge.answer_judge import FILINGS_RULES, JUDGE_MODEL

        from .live_filings import TASK as LIVE_FILINGS
        from .questions import load_live_filings, load_questions
        from .runner import rejudge

        filings = m.get("task") == LIVE_FILINGS
        load = load_live_filings if filings else load_questions
        ungraded_ids = {qid for qid, _, _ in plan["ungraded_slots"]}
        rejudge(
            out_dir,
            load(args.data or m["data"]),
            ids=ungraded_ids,
            model=m.get("judge") or JUDGE_MODEL,
            extra_rules=FILINGS_RULES if filings else "",
        )


def cmd_rejudge(args) -> None:
    from .live_filings import TASK as LIVE_FILINGS
    from .questions import load_live_filings, load_questions
    from .runner import rejudge

    out_dir = Path(args.run_dir)
    m = json.loads((out_dir / "manifest.json").read_text())
    from judge.answer_judge import FILINGS_RULES, JUDGE_MODEL

    filings = m.get("task") == LIVE_FILINGS
    load = load_live_filings if filings else load_questions
    rejudge(out_dir, load(args.data or m["data"]), ids=set(args.ids.split(",")) if args.ids else None,
            model=m.get("judge") or JUDGE_MODEL, extra_rules=FILINGS_RULES if filings else "")


def cmd_summary(args) -> None:
    from judge.board_summary import write_summary

    print(write_summary(Path(args.run_dir)).read_text())


def cmd_grade(args) -> None:
    from judge.majority import grade_extra

    from .live_filings import TASK as LIVE_FILINGS
    from .questions import load_live_filings, load_questions

    out_dir = Path(args.run_dir)
    m = json.loads((out_dir / "manifest.json").read_text())
    load = load_live_filings if m.get("task") == LIVE_FILINGS else load_questions
    grade_extra(out_dir, load(args.data or m["data"]), grading=args.grading, concurrency=args.concurrency)


def cmd_majority(args) -> None:
    from judge.majority import finalize

    finalize(Path(args.run_dir), Path(args.out_dir))


def cmd_tiers(args) -> None:
    from judge.tiers import write_tiers

    print(write_tiers(Path(args.run_dir)).read_text())


def cmd_live_collect(args) -> None:
    from .live_collect import DEFAULT_OFFSETS, collect
    from .questions import load_live_items

    items = load_live_items(args.data)
    if args.ids:
        wanted = set(args.ids.split(","))
        items = [i for i in items if i["id"] in wanted]
    if not items:
        raise SystemExit("no live items selected")
    keys = _vendor_list(args.vendors)
    missing = [k for k in adapters.required_env(keys) if not os.environ.get(k)]
    if missing:
        raise SystemExit(f"missing environment variables: {', '.join(missing)}")
    offsets = [int(x) for x in args.offsets.split(",") if x] if args.offsets else list(DEFAULT_OFFSETS)
    out_dir = Path(args.out) / f"equity_{time.strftime('%Y%m%d-%H%M%S')}"
    collect(items, keys, out_dir=out_dir, trade_date=date.fromisoformat(args.date), offsets=offsets,
            close_override=args.close_time, rotate_wordings=not args.item_template)
    print(f"grade with: finsearch live-grade {out_dir}")


def cmd_live_grade(args) -> None:
    from judge.live_answer_keys import close_source
    from judge.live_grade import grade

    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set (answers are extracted with the agent model)")
    grade(Path(args.run_dir), close_source=close_source(args.closes, args.close_source))


def cmd_live_filings(args) -> None:
    from .live_filings import run
    from .questions import load_live_filings
    from .runner import check_env

    out_dir = Path(args.resume) if args.resume else Path(args.out) / time.strftime("%Y%m%d-%H%M%S")
    manifest = out_dir / "manifest.json"
    if args.resume and manifest.exists():          # a resumed run keeps its settings
        m = json.loads(manifest.read_text())
        args.data, args.vendors = m["data"], ",".join(m["vendors"])
        args.today = "" if m["today_in_prompt"] == "send date (New York)" else m["today_in_prompt"]
        args.ids = ",".join(m["question_ids"])
    if not args.data:
        raise SystemExit("--data is required (a live-lookup-filings.jsonl file or a folder holding it)")
    questions = load_live_filings(args.data)
    if args.ids:
        wanted = set(args.ids.split(","))
        questions = [q for q in questions if q["id"] in wanted]
    if not questions:
        raise SystemExit("no live filings questions selected")
    keys = _vendor_list(args.vendors)
    check_env(keys)
    run(questions, keys, out_dir=out_dir, today=args.today, data_label=args.data, concurrency=args.concurrency)


def main(argv: list[str] | None = None) -> None:
    load_dotenv(Path.cwd() / ".env")
    ap = argparse.ArgumentParser(prog="finsearch", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vendor-module", action="append", default=[], help="import a module that registers extra adapters")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("vendors", help="list search APIs").set_defaults(fn=cmd_vendors)

    p = sub.add_parser("run", help="historical and multi-hop lookup")
    p.add_argument("--data", default="", help="hf:<owner>/<name>[@rev], a local folder, or a .jsonl file "
                                              f"(default hf:{config.DATASET_REPO})")
    p.add_argument("--tasks", default="historical-lookup,multi-hop-lookup")
    p.add_argument("--vendors", required=False, default="exa_lite")
    p.add_argument("--repeats", type=int, default=config.DEFAULT_REPEATS)
    p.add_argument("--mode", choices=sorted(config.BUDGETS), default="search",
                   help="search (the board): no page fetching; search_fetch: adds a fetch budget")
    p.add_argument("--today", default=config.DEFAULT_TODAY, help="date the agent is told is today")
    p.add_argument("--ids", default="", help="comma-separated question ids")
    p.add_argument("--limit", type=int, default=0, help="first N questions of each task (smoke tests)")
    p.add_argument("--out", default="runs")
    p.add_argument("--resume", default="", help="run directory to continue")
    p.add_argument("--retry-vendor-errors", action="store_true",
                   help="with --resume: run again the answers whose every search call failed (old rows backed up)")
    p.add_argument("--single-concurrency", type=int, default=64)
    p.add_argument("--multi-concurrency", type=int, default=32)
    p.add_argument("--no-warm-up", action="store_true", help="skip the untimed warm-up search per vendor")
    p.add_argument("--no-judge", action="store_true",
                   help="don't grade the answers; rows carry judge_error 'not graded' and `rejudge` grades them later")
    p.add_argument("--model", default="", choices=["", *config.MODEL_EFFORT],
                   help="one agent model for every question (the model baselines); default: each class's model")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("latency", help="latency pass: each vendor on its own, one call in flight, not graded")
    p.add_argument("--data", default="", help="as for run (default hf:" + config.DATASET_REPO + ")")
    p.add_argument("--tasks", default="historical-lookup,multi-hop-lookup")
    p.add_argument("--vendors", required=True, help="comma-separated; they run one after another")
    p.add_argument("--ids", default="", help="comma-separated question ids (default: every question of --tasks)")
    p.add_argument("--mode", choices=sorted(config.BUDGETS), default="search")
    p.add_argument("--today", default=config.DEFAULT_TODAY, help="date the agent is told is today")
    p.add_argument("--out", default="", help="pass directory (default runs/latency/<stamp>); an existing one continues")
    p.add_argument("--summary-only", action="store_true", help="rebuild latency.md for --out without running anything")
    p.set_defaults(fn=cmd_latency)

    p = sub.add_parser("retry", help="retry missing slots and harness-side failures without laundering vendor errors")
    p.add_argument("run_dir")
    p.add_argument("--dry-run", action="store_true", help="print the retry plan without executing API calls")
    p.add_argument("--json", action="store_true", help="print the retry plan as JSON")
    p.add_argument("--include-ungraded", action="store_true", help="also re-grade rows with judge_error")
    p.add_argument("--data", default="", help="default: the dataset recorded in the run's manifest")
    p.set_defaults(fn=cmd_retry)

    p = sub.add_parser("rejudge", help="re-grade a run")
    p.add_argument("run_dir")
    p.add_argument("--ids", default="", help="re-grade every row of these questions (after an answer-key change)")
    p.add_argument("--data", default="", help="default: the dataset recorded in the run's manifest")
    p.set_defaults(fn=cmd_rejudge)

    p = sub.add_parser("summary", help="rebuild a run's summary")
    p.add_argument("run_dir")
    p.set_defaults(fn=cmd_summary)

    p = sub.add_parser("grade", help="grade a run again: grading 2 (every answer) or 3 (the tiebreak)")
    p.add_argument("run_dir")
    p.add_argument("--grading", type=int, choices=(2, 3), required=True,
                   help="2: every answer; 3: only answers where gradings 1 and 2 disagree")
    p.add_argument("--data", default="", help="default: the dataset recorded in the run's manifest")
    p.add_argument("--concurrency", type=int, default=16)
    p.set_defaults(fn=cmd_grade)

    p = sub.add_parser("majority", help="final grades: majority of gradings 1, 2 and 3, in a new run directory")
    p.add_argument("run_dir")
    p.add_argument("out_dir", help="new directory for the final run (must not exist)")
    p.set_defaults(fn=cmd_majority)

    p = sub.add_parser("tiers", help="McNemar tiers per task from a run's results.jsonl -> tiers.json")
    p.add_argument("run_dir")
    p.set_defaults(fn=cmd_tiers)

    p = sub.add_parser("live-collect", help="live lookup: ask the vendors at set delays after the close")
    p.add_argument("--date", required=True, help="trading day whose close stocks are asked about (YYYY-MM-DD)")
    p.add_argument("--offsets", default="", help="seconds after the close (default 5,300,3600: 5 s, 5 min, 1 h)")
    p.add_argument("--vendors", default="exa_lite")
    p.add_argument("--ids", default="")
    p.add_argument("--data", default="")
    p.add_argument("--close-time", default="", help="HH:MM New York time, for days outside the built-in calendar")
    p.add_argument("--item-template", action="store_true",
                   help="send each item's query_template at every delay (default: a different wording per delay, as on the board)")
    p.add_argument("--out", default="runs/live")
    p.set_defaults(fn=cmd_live_collect)

    p = sub.add_parser("live-grade", help="grade a live lookup run")
    p.add_argument("run_dir")
    p.add_argument("--closes", default="", help="answer key: a JSONL file, a folder, hf:<owner>/<name>, or mock")
    p.add_argument("--close-source", default="", help="module:Class implementing CloseSource (gets --closes as its argument)")
    p.set_defaults(fn=cmd_live_grade)

    p = sub.add_parser("live-filings", help="live filings: ask every vendor each question once, graded")
    p.add_argument("--data", default="", help="live-lookup-filings.jsonl, a folder holding it, or hf:<owner>/<name>[@rev]")
    p.add_argument("--vendors", default="exa_lite")
    p.add_argument("--today", default="", help="date the agent is told is today (default: the New York date of each send)")
    p.add_argument("--ids", default="", help="comma-separated question ids")
    p.add_argument("--out", default="runs/live-filings")
    p.add_argument("--resume", default="", help="run directory to continue")
    p.add_argument("--concurrency", type=int, default=32)
    p.set_defaults(fn=cmd_live_filings)

    args = ap.parse_args(argv)
    for m in args.vendor_module:
        adapters.load_module(m)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
