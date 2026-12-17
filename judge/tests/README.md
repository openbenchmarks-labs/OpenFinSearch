# tests

Offline tests for the judge. Run them all from the repo root with `.venv/bin/pytest`.

- `test_answer_judge.py` — Reading the judge's verdict out of its reply, even when other braces come first; the judge model, the trap line, and Bedrock model ids.
- `test_board_summary.py` — Board math: accuracy across repeats, answers that change between repeats, failed judge calls, filing age bands, and answers whose every search failed (left out when the failure was ours, wrong when it was the tool's, in every task).
- `test_majority.py` — Majority grading: tiebreak selection, summing judge use, missing tiebreaks, and corrupt or malformed grading lines that are skipped and graded again.
- `test_tiers.py` — McNemar tiers: exact p-values, Holm adjustment, single-tool runs, zero-discordant pairs, the tier boundary, and accuracy ties independent of input order.
- `test_live_grade.py` — Live lookup grading of stock prices, the answer key readers, and the cost table.
