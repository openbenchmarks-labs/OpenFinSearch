"""Tiers: exact paired p-values, Holm adjustment, and tools grouped with their tier leader."""
import math

from judge.tiers import holm, paired_p, question_gaps, task_outcomes, tiers


def mcnemar(b, c):
    return min(1.0, 2 * sum(math.comb(b + c, i) for i in range(min(b, c) + 1)) / 2 ** (b + c))


def test_one_repeat_is_exact_mcnemar():
    assert paired_p([]) == paired_p([0, 0]) == 1.0
    for b in range(12):
        for c in range(12):
            assert math.isclose(paired_p([1] * b + [-1] * c), mcnemar(b, c))


def test_repeats_are_not_extra_questions():
    lead = {(q, r): q < 8 for q in range(10) for r in range(3)}      # ahead on 8 questions, behind on 2,
    other = {(q, r): q >= 8 for q in range(10) for r in range(3)}    # the same way in all 3 repeats
    assert sorted(question_gaps(lead, other)) == [-3] * 2 + [3] * 8
    assert math.isclose(paired_p(question_gaps(lead, other)), mcnemar(8, 2))      # 0.11, not mcnemar(24, 6) = 0.001
    assert tiers({"lead": lead, "other": other})["other"]["tier"] == 1


def test_only_answers_both_gave_count():
    assert question_gaps({("a", 0): True, ("a", 1): True}, {("a", 0): False, ("b", 0): True}) == [1]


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
