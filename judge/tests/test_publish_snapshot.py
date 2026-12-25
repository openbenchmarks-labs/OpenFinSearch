"""Offline unit and CLI tests for `/api/benchmarks` snapshot building and pre-publish gating."""
import json
from datetime import datetime, timezone

import pytest

from harness import cli
from judge.publish_payload import build_publish_payload
from judge.verify_snapshot import EXIT_BLOCKED, EXIT_OK, run_publish_check, verify_snapshot


def _write_run(run_dir, rows, *, started="2026-12-20T12:00:00+00:00", task=None):
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "data": "hf:openbenchmarks/OB-FinSearch",
        "mode": "search",
        "judge": "claude-opus-5-5",
        "started": started,
    }
    if task is not None:
        manifest["task"] = task
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    (run_dir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def _row(qid, setup, ok, *, task="historical-lookup", error=None, **extra):
    searches = (
        [{"status": "error", "error": error}]
        if error is not None
        else [{"status": "ok", "latency_ms": 180}]
    )
    return {
        "question_id": qid,
        "vendor": setup,
        "repeat": 0,
        "task": task,
        "correct": ok,
        "searches": searches,
        "llm_cost_usd": 0.002,
        "judge_cost_usd": 0.004,
        "vendor_cost_usd": 0.005,
        **extra,
    }


def _write_live(live_dir, offsets_present):
    live_dir.mkdir(parents=True, exist_ok=True)
    (live_dir / "config.json").write_text(
        json.dumps({"trade_date": "2026-12-18", "offsets": [5, 300, 3600], "vendors": ["exa_lite"]})
    )
    rows = [
        {
            "id": f"eq-{off}",
            "vendor": "exa_lite",
            "offset_s": off,
            "correct": off == 3600,
            "key_available": True,
            "error_class": None,
            "class": "close" if off == 3600 else "none",
        }
        for off in offsets_present
    ]
    (live_dir / "graded.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_builds_and_verifies_complete_snapshot_with_live_and_filings(tmp_path):
    now = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
    _write_run(
        tmp_path / "main",
        [_row("q1", "exa_lite", True), _row("q2", "parallel_fast", True)],
    )
    _write_live(tmp_path / "live", [5, 300, 3600])
    _write_run(
        tmp_path / "filings",
        [_row("f1", "exa_lite", True, task="live-filings", age_s=600)],
        task="live-filings",
    )

    out = tmp_path / "out" / "snapshot.json"
    payload, errors = run_publish_check(
        tmp_path / "main",
        live_dir=tmp_path / "live",
        filings_dir=tmp_path / "filings",
        out_path=out,
        now=now,
    )
    assert errors == []
    assert out.exists()
    assert payload["benchmark"] == "openfinsearch"
    assert payload["license"] == "CC-BY-4.0"
    assert payload["live"]["closing_prices"]["present_offsets_s"] == [5, 300, 3600]
    assert payload["live"]["same_day_filings"]["setups"][0]["accuracy"] == 1.0


def test_blocks_missing_live_window_stale_run_missing_price_and_ours_spike(tmp_path):
    now = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
    _write_run(
        tmp_path / "stale",
        [
            _row("q1", "unpriced_setup", False, error="HTTP 429: too many requests"),
            _row("q2", "unpriced_setup", True),
        ],
        started="2026-10-01T00:00:00+00:00",
    )
    _write_live(tmp_path / "incomplete_live", [5, 300])  # missing +3600s

    out = tmp_path / "blocked.json"
    _payload, errors = run_publish_check(
        tmp_path / "stale",
        live_dir=tmp_path / "incomplete_live",
        out_path=out,
        now=now,
    )
    assert not out.exists()  # fail closed: no file written
    joined = "\n".join(errors)
    assert "freshness:" in joined
    assert "not_measured:" in joined
    assert "+3600s" in joined
    assert "pricing:" in joined


def test_vendor_failures_do_not_trip_not_measured_gate(tmp_path):
    now = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
    _write_run(
        tmp_path / "vendor_miss",
        [
            _row("q1", "exa_lite", False, error="HTTP 503: service unavailable"),
            _row("q2", "exa_lite", True),
        ],
    )
    payload = build_publish_payload(tmp_path / "vendor_miss", generated_at=now)
    assert verify_snapshot(payload, now=now) == []


def test_cli_publish_check_exit_codes(tmp_path):
    _write_run(tmp_path / "ok_run", [_row("q1", "exa_lite", True)])
    out = tmp_path / "snapshot.json"
    with pytest.raises(SystemExit) as ok_exc:
        cli.main(["publish-check", str(tmp_path / "ok_run"), "--out", str(out)])
    assert ok_exc.value.code == EXIT_OK
    assert out.exists()

    _write_run(tmp_path / "bad_run", [_row("q1", "unknown_vendor", True)])
    with pytest.raises(SystemExit) as bad_exc:
        cli.main(["publish-check", str(tmp_path / "bad_run")])
    assert bad_exc.value.code == EXIT_BLOCKED
