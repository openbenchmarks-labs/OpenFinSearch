"""Offline unit tests for judge/diff.py and `finsearch diff`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from harness.cli import main as cli_main
from judge.diff import diff_runs, format_report


def _write_run(
    root: Path,
    name: str,
    *,
    manifest: dict | None = None,
    rows: list[dict] | None = None,
) -> Path:
    run_dir = root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest or {"data": "hf:openbenchmarks/OB-FinSearch", "judge": "claude-opus-5-5"}),
        encoding="utf-8",
    )
    (run_dir / "results.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in (rows or [])),
        encoding="utf-8",
    )
    return run_dir


def _row(q: str, vendor: str, ok: bool, *, task: str = "historical-lookup", repeat: int = 0, **kw) -> dict:
    return {"question_id": q, "vendor": vendor, "task": task, "repeat": repeat, "correct": ok, **kw}


def test_diff_detects_drift_ok_only_latency_and_fallbacks(tmp_path):
    qs = [f"q{i}" for i in range(1, 9)]
    old_dir = _write_run(
        tmp_path,
        "old",
        rows=[
            _row(q, "exa_lite", True, searches=[{"status": "ok", "latency_ms": 400}], wall_ms=1000, llm_cost_usd=0.02)
            for q in qs
        ],
    )
    new_dir = _write_run(
        tmp_path,
        "new",
        rows=[
            _row(
                q,
                "exa_lite",
                q not in {"q1", "q2", "q3", "q4", "q5", "q6"},
                searches=[
                    {"status": "error", "error": "HTTP 503", "latency_ms": 9999}
                    if q in {"q1", "q2"}
                    else {"status": "ok", "latency_ms": 1100}
                ],
                wall_ms=2000,
                llm_cost_usd=0.05,
                judge_model="claude-opus-5-5",
                judge_served_model="claude-sonnet-5-5" if q == "q3" else "claude-opus-5-5",
            )
            for q in qs
        ],
    )
    report = diff_runs(old_dir, new_dir)
    assert report["same_manifest"] is True
    cell = report["cells"][0]
    assert cell["compared_questions"] == 8
    assert cell["paired_old_accuracy"] == 1.0
    assert cell["paired_new_accuracy"] == 0.25
    assert cell["delta"] == -0.75
    assert cell["regressed"] == ["q1", "q2", "q3", "q4", "q5", "q6"]
    assert cell["mcnemar_p"] < 0.05
    assert cell["new_runtime"]["errors_by_class"]["vendor"] == 2
    assert cell["new_runtime"]["judge_fallbacks"] == 1
    assert cell["old_runtime"]["search_ms_median"] == 400
    assert cell["new_runtime"]["search_ms_median"] == 1100
    assert "exa_lite" in format_report(report)


def test_diff_handles_missing_questions_mixed_repeats_and_manifest_changes(tmp_path):
    old_dir = _write_run(
        tmp_path,
        "old",
        manifest={"data": "set-1", "judge": "claude-opus-5-5"},
        rows=[
            _row("q1", "tavily", True, repeat=0),
            _row("q1", "tavily", True, repeat=1),
            _row("q1", "tavily", False, repeat=2),
            _row("q2", "tavily", True, repeat=0),
        ],
    )
    new_dir = _write_run(
        tmp_path,
        "new",
        manifest={"data": "set-2", "judge": "claude-sonnet-5-5"},
        rows=[
            _row("q1", "tavily", False, repeat=0),
            _row("q1", "tavily", False, repeat=1),
            _row("q1", "tavily", True, repeat=2),
            _row("q3", "tavily", True, repeat=0),
        ],
    )
    report = diff_runs(old_dir, new_dir)
    assert report["same_manifest"] is False
    assert set(report["manifest_diffs"]) == {"data", "judge"}
    cell = report["cells"][0]
    assert cell["compared_questions"] == 1
    assert cell["missing_in_old"] == ["q3"]
    assert cell["missing_in_new"] == ["q2"]
    assert cell["old_mixed_repeats"] == ["q1"]
    assert cell["new_mixed_repeats"] == ["q1"]
    assert cell["regressed"] == ["q1"]


def test_diff_cli_json_and_error_handling(tmp_path, capsys):
    old_dir = _write_run(tmp_path, "old", rows=[_row("q1", "exa_lite", True)])
    new_dir = _write_run(tmp_path, "new", rows=[_row("q1", "exa_lite", False)])
    cli_main(["diff", str(old_dir), str(new_dir), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["cells"][0]["regressed"] == ["q1"]

    with pytest.raises(SystemExit, match="run directory not found"):
        diff_runs(tmp_path / "missing", new_dir)

    bad_dir = _write_run(tmp_path, "bad")
    (bad_dir / "results.jsonl").write_text("{bad\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="malformed JSONL"):
        diff_runs(old_dir, bad_dir)
