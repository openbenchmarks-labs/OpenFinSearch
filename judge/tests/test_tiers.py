"""McNemar tiers: exact p-values, Holm adjustment, and tools grouped with their tier leader."""
import math

from judge import tiers as tiers_mod
from judge.tiers import holm, mcnemar, task_outcomes, tiers


def test_mcnemar_exact():
    assert mcnemar(0, 0) == 1.0
    assert math.isclose(mcnemar(10, 0), 2 / 2 ** 10)
    assert math.isclose(mcnemar(3, 3), 1.0)


def test_holm_step_down():
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


def outcomes(pattern):
    return {(str(i), 0): c == "1" for i, c in enumerate(pattern)}


def test_tiers_group_tools_the_test_cannot_separate():
    lead = outcomes("1" * 40)
    close = outcomes("1" * 38 + "00")        # 2 discordant pairs: same tier as the leader
    far = outcomes("1" * 20 + "0" * 20)      # 20 discordant pairs: next tier
    farther = outcomes("1" * 19 + "0" * 21)  # one answer from far: joins far's tier
    t = tiers({"lead": lead, "close": close, "far": far, "farther": farther})
    assert [t[v]["tier"] for v in ("lead", "close", "far", "farther")] == [1, 1, 2, 2]
    assert t["close"]["vs_leader"][0] == "lead" and t["farther"]["vs_leader"][0] == "far"
    assert t["lead"]["vs_leader"] is None and next(iter(t)) == "lead"


def test_outcomes_follow_the_board_rules():
    rows = [{"question_id": "a", "vendor": "x", "repeat": 0, "task": "t", "correct": True},
            {"question_id": "b", "vendor": "x", "repeat": 0, "task": "t", "correct": True, "judge_error": "parse"},
            {"question_id": "c", "vendor": "x", "repeat": 0, "task": "t", "correct": True,
             "searches": [{"status": "error", "error": "HTTP 503"}]}]
    assert task_outcomes(rows)["t"]["x"] == {("a", 0): True, ("c", 0): False}   # b left out; c the vendor's failure


def test_zero_discordant_pairs_and_single_tool_runs():
    solo = tiers({"solo": outcomes("1110")})
    assert solo == {"solo": {"tier": 1, "acc": 75.0, "vs_leader": None}}
    same = tiers({"a": outcomes("1110"), "b": outcomes("1110")})
    assert [same[v]["tier"] for v in "ab"] == [1, 1]
    assert same["b"]["vs_leader"] == ("a", 1.0, 0, 0)      # four shared answers, no discordant pair
    assert mcnemar(0, 0) == 1.0
    assert holm([]) == []
    assert holm([0.05]) == [0.05]


def test_tools_with_no_shared_questions_are_not_ranked_apart():
    a = {("a1", 0): True, ("a2", 0): True}
    b = {("b1", 0): False, ("b2", 0): False}
    t = tiers({"a": a, "b": b})
    assert t["b"]["tier"] == 1 and t["b"]["vs_leader"] == ("a", 1.0, 0, 0)


def test_tier_boundary_is_inclusive(monkeypatch):
    # Ten shared answers: leader right on all, other right on four -> b=6, c=0, exact p = 2 / 2**6 = 0.03125.
    # Six more answers that only the other tool has keep both accuracies at 62.5%.
    lead = {**{(f"c{i}", 0): True for i in range(10)}, **{(f"x{i}", 0): False for i in range(6)}}
    other = {**{(f"c{i}", 0): i < 4 for i in range(10)}, **{(f"y{i}", 0): True for i in range(6)}}
    assert sum(lead.values()) / len(lead) == sum(other.values()) / len(other) == 0.625
    assert tiers({"lead": lead, "other": other})["other"]["tier"] == 2
    monkeypatch.setattr(tiers_mod, "ALPHA", 0.03125)
    t = tiers({"lead": lead, "other": other})
    assert t["other"]["tier"] == 1
    assert t["other"]["vs_leader"] == ("lead", round(0.03125, 4), 6, 0)


def test_equal_accuracy_tie_does_not_depend_on_input_order():
    common = [f"c{i}" for i in range(10)]
    a = {**{k: True for k in common}, **{f"x{i}": False for i in range(6)}}
    b = {**{k: i < 4 for i, k in enumerate(common)}, **{f"y{i}": True for i in range(6)}}
    assert sum(a.values()) / len(a) == sum(b.values()) / len(b) == 0.625
    first = tiers({"b": b, "a": a})
    second = tiers({"a": a, "b": b})
    assert first == second
    assert {v: first[v]["tier"] for v in first} == {"a": 1, "b": 2}   # tool name breaks the accuracy tie
    assert list(second) == ["a", "b"]
