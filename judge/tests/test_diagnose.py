import json

from judge.diagnose import classify_failure, diagnose_vendor, write_diagnostics


def row(q, v, rep, ok, **kw):
    return {"question_id": q, "vendor": v, "repeat": rep, "correct": ok, "task": "historical-lookup",
            "searches": [{"status": "ok", "results": []}], **kw}


def test_classify_failure_modes():
    assert classify_failure(row("q1", "t", 0, False, vendor_error=True)) == "vendor_error"
    assert classify_failure(row("q2", "t", 0, False, failure_mode="trap_hit")) == "trap_hit"
    assert classify_failure(row("q3", "t", 0, False, failure_mode="precision_tolerance")) == "precision_tolerance"
    assert classify_failure(row("q4", "t", 0, False, failure_mode="partial_answer")) == "partial_answer"
    assert classify_failure(row("q5", "t", 0, False, failure_mode="wrong_or_missing")) == "wrong_or_missing"
    assert classify_failure(row("q6", "t", 0, False)) == "unclassified"


def test_tier_lift_and_write(tmp_path):
    rows = []
    for i in range(10):
        for rep in range(3):
            rows.append(row(f"q{i}", "leader", rep, not (i == 9 and rep < 2)))
            ok = i < 6
            rows.append(row(f"q{i}", "tavily", rep, ok, failure_mode=None if ok else "wrong_or_missing"))
    d = diagnose_vendor(rows, "tavily")
    assert d["tier"] > 1 and d["clusters"][0]["mode"] == "wrong_or_missing" and d["clusters"][0]["projected_tier"] == 1

    (tmp_path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    md = write_diagnostics(tmp_path, "tavily")
    assert md.exists() and (tmp_path / "diagnostics_tavily.json").exists()
