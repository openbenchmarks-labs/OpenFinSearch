"""Grading twice with a tiebreak: what grading 3 is asked to grade, and the majority that becomes the final grade."""
import json

import pytest

from judge import majority


def row(q, v, ok, rep=0, **kw):
    return {"question_id": q, "vendor": v, "repeat": rep, "correct": ok, "answer": "A", "reference_answer": "R",
            "task": "historical-lookup", "judge_input_tokens": 10, "judge_output_tokens": 1, "judge_cost_usd": 0.1, **kw}


def g(q, v, ok, rep=0, **kw):
    return {"question_id": q, "vendor": v, "repeat": rep, "correct": ok, "reason": f"g {ok}",
            "judge_input_tokens": 10, "judge_output_tokens": 1, "judge_cost_usd": 0.1, **kw}


def by_key(*gs):
    return {majority.key(x): x for x in gs}


def test_tiebreak_grades_only_disagreements():
    rows = [row("a", "x", True), row("b", "x", False), row("c", "x", True)]
    g2 = by_key(g("a", "x", True), g("b", "x", True), g("c", "x", False))
    todo = majority.to_grade(rows, 3, g2, done=by_key(g("c", "x", True)))
    assert [r["question_id"] for r in todo] == ["b"]          # a agrees; c is already graded


def test_majority_and_summed_judge_use():
    rows = [row("a", "x", True), row("b", "x", False), row("c", "x", True), row("d", "x", False)]
    g2 = by_key(g("a", "x", True), g("b", "x", True), g("c", "x", False), g("d", "x", False))
    g3 = by_key(g("b", "x", True), g("c", "x", False))
    out = {r["question_id"]: r for r in majority.majority_rows(rows, g2, g3)}
    assert [out[q]["correct"] for q in "abcd"] == [True, True, False, False]
    assert out["a"]["correct_g3"] is None and out["a"]["judge_cost_usd"] == 0.2   # two gradings
    assert out["b"]["correct_g1"] is False and out["b"]["correct_g3"] is True
    assert out["b"]["judge_input_tokens"] == 30 and out["b"]["reason_g3"] == "g True"


def test_missing_tiebreak_stops():
    with pytest.raises(SystemExit, match="grading 3"):
        majority.majority_rows([row("a", "x", True)], by_key(g("a", "x", False)), {})


def test_failed_judge_calls_are_not_loaded(tmp_path):
    (tmp_path / "gradings").mkdir()
    (tmp_path / "gradings" / "g2.jsonl").write_text(
        json.dumps(g("a", "x", True)) + "\n" + json.dumps({"question_id": "b", "vendor": "x", "repeat": 0,
                                                            "judge_error": "parse"}) + "\n")
    assert set(majority.load_grading(tmp_path, 2)) == {("a", "x", 0)}


def test_grade_extra_and_finalize(tmp_path, monkeypatch):
    rows = [row("a", "x", True), row("b", "x", False)]
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "manifest.json").write_text(json.dumps({"data": "d", "judge": "claude-opus-5-5"}))
    verdicts = {2: {"a": True, "b": True}, 3: {"b": False}}
    grading = {"n": 2}
    monkeypatch.setattr(majority, "judge_client", lambda model: None)
    monkeypatch.setattr(majority, "judge", lambda c, q, ans, model, extra_rules: {
        "correct": verdicts[grading["n"]][q["id"]], "reason": "r", "judge_input_tokens": 5, "judge_output_tokens": 1})
    qs = [{"id": "a", "answer": "R"}, {"id": "b", "answer": "R"}]
    assert majority.grade_extra(tmp_path, qs, grading=2) == 0
    grading["n"] = 3
    majority.grade_extra(tmp_path, qs, grading=3)
    assert len((tmp_path / "gradings" / "g3.jsonl").read_text().splitlines()) == 1   # only b split
    majority.finalize(tmp_path, tmp_path / "final")
    final = {r["question_id"]: r for r in map(json.loads, (tmp_path / "final" / "results.jsonl").read_text().splitlines())}
    assert final["a"]["correct"] is True and final["b"]["correct"] is False
    assert "majority" in json.loads((tmp_path / "final" / "manifest.json").read_text())["grading"]
    assert (tmp_path / "final" / "summary.md").exists()


def test_load_grading_skips_corrupt_and_malformed_lines(tmp_path, capsys):
    (tmp_path / "gradings").mkdir()
    (tmp_path / "gradings" / "g3.jsonl").write_text("\n".join([
        json.dumps(g("a", "x", True)),
        "{not json",
        "[]",
        json.dumps({"question_id": "b", "vendor": "x", "repeat": 0}),                    # no verdict
        json.dumps({"question_id": "c", "vendor": "x", "repeat": 0, "correct": "yes"}),  # not a bool
        json.dumps({"question_id": "d", "vendor": "x", "repeat": 0, "judge_error": "parse"}),
    ]) + "\n")
    assert set(majority.load_grading(tmp_path, 3)) == {("a", "x", 0)}
    assert "4 malformed record(s)" in capsys.readouterr().err


def test_malformed_tiebreak_is_ignored_and_regraded(tmp_path, monkeypatch):
    """A stopped --grading 3 pass left a truncated line and a record with no verdict; the next pass fixes both."""
    rows = [row("a", "x", True), row("b", "x", False)]
    (tmp_path / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "manifest.json").write_text(json.dumps({"data": "d", "judge": "claude-opus-5-5"}))
    (tmp_path / "gradings").mkdir()
    (tmp_path / "gradings" / "g2.jsonl").write_text(
        json.dumps(g("a", "x", True)) + "\n" + json.dumps(g("b", "x", True)) + "\n")
    (tmp_path / "gradings" / "g3.jsonl").write_text(
        json.dumps({"question_id": "b", "vendor": "x", "repeat": 0}) + "\n"
        + '{"question_id": "b", "vendor": "x", "repeat": 0, "correct": fals\n')
    monkeypatch.setattr(majority, "judge_client", lambda model: None)
    monkeypatch.setattr(majority, "judge", lambda c, q, ans, model, extra_rules: {
        "correct": False, "reason": "r", "judge_input_tokens": 5, "judge_output_tokens": 1})
    qs = [{"id": "a", "answer": "R"}, {"id": "b", "answer": "R"}]
    assert majority.grade_extra(tmp_path, qs, grading=3) == 0
    assert len(majority.load_grading(tmp_path, 3)) == 1
    final = majority.majority_rows(rows, majority.load_grading(tmp_path, 2), majority.load_grading(tmp_path, 3))
    assert {r["question_id"]: r["correct"] for r in final} == {"a": True, "b": False}


def test_malformed_tiebreak_verdict_stops_with_clear_message():
    rows = [row("a", "x", True)]
    g2 = by_key(g("a", "x", False))
    g3 = {("a", "x", 0): {"question_id": "a", "vendor": "x", "repeat": 0, "reason": "no verdict"}}
    with pytest.raises(SystemExit, match="grading 3.*malformed"):
        majority.majority_rows(rows, g2, g3)
    with pytest.raises(SystemExit, match="grading 2.*malformed"):
        majority.majority_rows(rows, {("a", "x", 0): {"question_id": "a", "vendor": "x", "repeat": 0}}, {})


def test_malformed_judge_response_is_recorded_as_failed(tmp_path, monkeypatch):
    rows = [row("a", "x", True)]
    (tmp_path / "results.jsonl").write_text(json.dumps(rows[0]) + "\n")
    (tmp_path / "manifest.json").write_text(json.dumps({"data": "d", "judge": "claude-opus-5-5"}))
    monkeypatch.setattr(majority, "judge_client", lambda model: None)
    monkeypatch.setattr(majority, "judge", lambda *a, **k: {})
    assert majority.grade_extra(tmp_path, [{"id": "a", "answer": "R"}], grading=2) == 1
    rec = json.loads((tmp_path / "gradings" / "g2.jsonl").read_text().splitlines()[0])
    assert rec["judge_error"].startswith("malformed judge response")
