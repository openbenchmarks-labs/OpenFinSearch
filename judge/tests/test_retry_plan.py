"""Offline unit and end-to-end tests for failure-class-aware retry planning (`finsearch retry`)."""
import json

from harness import cli
from judge.board_summary import compute_summary
from judge.retry_plan import build_retry_plan, is_majority_settled, prune_slots_for_rerun


def _write_run(run_dir, manifest, rows):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    (run_dir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def _row(qid, vendor, repeat, *, ok=True, error=None, task="historical-lookup", **extra):
    searches = (
        [{"status": "error", "error": error}]
        if error is not None
        else [{"status": "ok", "latency_ms": 50}]
    )
    return {
        "question_id": qid,
        "vendor": vendor,
        "repeat": repeat,
        "task": task,
        "correct": ok,
        "searches": searches,
        **extra,
    }


def test_queues_harness_failures_and_preserves_vendor_failures(tmp_path):
    manifest = {"vendors": ["exa_lite"], "question_ids": ["q1", "q2", "q3", "q4"], "repeats": 1}
    rows = [
        _row("q1", "exa_lite", 0, ok=False, error="HTTP 429: too many requests"),
        _row("q2", "exa_lite", 0, ok=False, error="HTTP 402: out of credits"),
        _row("q3", "exa_lite", 0, ok=False, error="ConnectionError: NameResolutionError"),
        _row("q4", "exa_lite", 0, ok=False, error="HTTP 503: service unavailable"),
    ]
    _write_run(tmp_path, manifest, rows)

    plan = build_retry_plan(tmp_path)
    assert plan["harness_retry_slots"] == [
        ("q1", "exa_lite", 0),
        ("q2", "exa_lite", 0),
        ("q3", "exa_lite", 0),
    ]
    assert plan["skipped_vendor_failures"] == {"exa_lite": 1}
    assert ("q4", "exa_lite", 0) not in plan["rerun_slots"]


def test_resumes_only_missing_repeat_indices_without_duplicating_rows(tmp_path):
    manifest = {"vendors": ["tavily"], "question_ids": ["q1", "q2"], "repeats": 2}
    rows = [
        _row("q1", "tavily", 0, ok=True),
        _row("q2", "tavily", 0, ok=False, error="HTTP 429: rate limit"),
        _row("q1", "tavily", 1, ok=True),
    ]
    _write_run(tmp_path, manifest, rows)

    plan = build_retry_plan(tmp_path)
    assert plan["missing_slots"] == [("q2", "tavily", 1)]
    assert plan["harness_retry_slots"] == [("q2", "tavily", 0)]
    assert plan["rerun_slots"] == [("q2", "tavily", 1), ("q2", "tavily", 0)]

    backup = prune_slots_for_rerun(tmp_path, plan["rerun_slots"])
    assert backup is not None and backup.exists()
    remaining = [json.loads(line) for line in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert [(r["question_id"], r["repeat"]) for r in remaining] == [("q1", 0), ("q1", 1)]


def test_skips_settled_majority_graded_rows_and_queues_ungraded_when_requested(tmp_path):
    manifest = {"vendors": ["brave"], "question_ids": ["q1", "q2", "q3", "q4"], "repeats": 1}
    rows = [
        _row(
            "q1",
            "brave",
            0,
            ok=False,
            error="HTTP 429: too many requests",
            correct_g1=True,
            correct_g2=False,
            correct_g3=False,
        ),
        _row("q2", "brave", 0, ok=False, judge_error="parse"),
        _row("q3", "brave", 0, ok=True, correct_g1=True, correct_g2=True),
        _row(
            "q4",
            "brave",
            0,
            ok=False,
            error="HTTP 429: too many requests",
            correct_g1=True,
            correct_g2=False,
            correct_g3=None,
        ),
    ]
    _write_run(tmp_path, manifest, rows)
    assert not is_majority_settled(rows[3])

    default_plan = build_retry_plan(tmp_path, include_ungraded=False)
    assert default_plan["rerun_slots"] == [("q4", "brave", 0)]
    assert default_plan["ungraded_slots"] == []
    assert default_plan["settled_majority_skipped"] == 2

    with_ungraded = build_retry_plan(tmp_path, include_ungraded=True)
    assert with_ungraded["ungraded_slots"] == [("q2", "brave", 0)]


def test_cli_retry_dry_run_and_json_without_modifying_results(tmp_path, capsys):
    manifest = {"vendors": ["exa_lite"], "question_ids": ["q1", "q2"], "repeats": 1}
    rows = [
        _row("q1", "exa_lite", 0, ok=False, error="HTTP 429: too many requests"),
        _row("q2", "exa_lite", 0, ok=False, error="ReadTimeout: timed out"),
    ]
    _write_run(tmp_path, manifest, rows)
    before = (tmp_path / "results.jsonl").read_text()

    cli.main(["retry", str(tmp_path), "--dry-run"])
    out = capsys.readouterr().out
    assert "harness errors (queued):  1" in out
    assert "vendor errors (kept):     1" in out
    assert "exa_lite=1" in out
    assert (tmp_path / "results.jsonl").read_text() == before

    cli.main(["retry", str(tmp_path), "--dry-run", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["harness_retry_slots"] == [["q1", "exa_lite", 0]]
    assert payload["skipped_vendor_failures"] == {"exa_lite": 1}


def test_partial_search_failure_is_not_treated_as_all_failed_slot(tmp_path):
    manifest = {"vendors": ["exa_lite"], "question_ids": ["q1"], "repeats": 1}
    rows = [
        _row(
            "q1",
            "exa_lite",
            0,
            ok=False,
            searches=[
                {"status": "error", "error": "HTTP 429: rate limit"},
                {"status": "ok", "latency_ms": 80},
            ],
        )
    ]
    _write_run(tmp_path, manifest, rows)

    plan = build_retry_plan(tmp_path)
    assert plan["rerun_slots"] == []
    assert plan["skipped_vendor_failures"] == {}


def test_end_to_end_cli_retry_recovers_harness_failure_and_keeps_vendor_failure_wrong(tmp_path, monkeypatch):
    from harness import questions as q_mod
    from harness import runner as r_mod

    manifest = {
        "data": "local-test",
        "vendors": ["exa_lite", "tavily"],
        "question_ids": ["q1", "q2"],
        "repeats": 1,
        "mode": "search",
        "today_in_prompt": "2026-12-21",
    }
    initial_rows = [
        _row("q1", "exa_lite", 0, ok=False, error="HTTP 429: rate limit"),
        _row("q2", "exa_lite", 0, ok=True),
        _row("q1", "tavily", 0, ok=False, error="HTTP 503: service unavailable"),
        _row("q2", "tavily", 0, ok=True),
    ]
    _write_run(tmp_path, manifest, initial_rows)

    seen_calls = []
    monkeypatch.setattr(r_mod, "check_env", lambda vendors, grade=True: None)
    monkeypatch.setattr(
        q_mod,
        "load_questions",
        lambda src: [
            {"id": "q1", "question": "Q1?", "answer": "A1", "search": "single", "task": "historical-lookup"},
            {"id": "q2", "question": "Q2?", "answer": "A2", "search": "single", "task": "historical-lookup"},
        ],
    )

    def fake_run(qs, vendors, *, out_dir, **kwargs):
        seen_calls.append(([q["id"] for q in qs], list(vendors), kwargs["retry_vendor_errors"]))
        with open(out_dir / "results.jsonl", "a") as fh:
            fh.write(json.dumps(_row("q1", "exa_lite", 0, ok=True)) + "\n")
        return out_dir

    monkeypatch.setattr(r_mod, "run", fake_run)

    cli.main(["retry", str(tmp_path)])
    assert seen_calls == [(["q1"], ["exa_lite"], False)]

    final_rows = [json.loads(line) for line in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert len(final_rows) == 4
    by_cell = {
        c["vendor"]: c["accuracy"]
        for c in compute_summary(final_rows)["cells"]
        if c["task"] == "historical-lookup"
    }
    assert by_cell == {"exa_lite": 1.0, "tavily": 0.5}


def test_end_to_end_live_filings_retry_and_ungraded_rejudge(tmp_path, monkeypatch):
    from harness import live_filings as lf_mod
    from harness import questions as q_mod
    from harness import runner as r_mod

    manifest = {
        "task": "live-filings",
        "data": "local-filings",
        "vendors": ["exa_lite"],
        "question_ids": ["f1", "f2"],
        "repeats": 1,
        "today_in_prompt": "send date (New York)",
        "judge": "claude-sonnet-5-5",
    }
    rows = [
        _row("f1", "exa_lite", 0, task="live-filings", ok=False, error="HTTP 402: out of credits"),
        _row("f2", "exa_lite", 0, task="live-filings", ok=False, judge_error="refusal"),
    ]
    _write_run(tmp_path, manifest, rows)

    filings_calls = []
    rejudge_calls = []
    monkeypatch.setattr(r_mod, "check_env", lambda vendors, grade=True: None)
    monkeypatch.setattr(
        q_mod,
        "load_live_filings",
        lambda src: [
            {"id": "f1", "question": "F1?", "answer": "A1", "filed_at": "2026-12-21T15:00:00Z"},
            {"id": "f2", "question": "F2?", "answer": "A2", "filed_at": "2026-12-21T15:00:00Z"},
        ],
    )
    monkeypatch.setattr(
        lf_mod,
        "run",
        lambda qs, vendors, *, out_dir, data_label, today: filings_calls.append(
            ([q["id"] for q in qs], list(vendors), today)
        ),
    )
    monkeypatch.setattr(
        r_mod,
        "rejudge",
        lambda out_dir, qs, *, ids, model, extra_rules: rejudge_calls.append(
            (set(ids), model, bool(extra_rules))
        ),
    )

    cli.main(["retry", str(tmp_path), "--include-ungraded"])
    assert filings_calls == [(["f1"], ["exa_lite"], "")]
    assert rejudge_calls == [({"f2"}, "claude-sonnet-5-5", True)]
