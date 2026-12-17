# judge

Grades the agent's answers against ground truth. No search or agent code lives here.

- `answer_judge.py` — Asks Claude whether each answer matches the reference answer within its tolerance: Opus 5.5 for historical and multi-hop lookup, Sonnet 5.5 for live filings. Runs on the Anthropic API, or on Amazon Bedrock with `JUDGE_BACKEND=bedrock`.
- `answer_judge_prompt.txt` — Instructions the judge sees.
- `majority.py` — Grading twice with a tiebreak. `finsearch grade --grading 2` grades every answer again, `--grading 3` grades only the answers where the first two gradings disagree, and `finsearch majority` writes a new run whose final grade is the majority. The separate verdicts stay on each row. A failed judge call, a corrupt JSON line and a verdict without a boolean `correct` are skipped with a warning and graded again on the next pass; `finsearch majority` stops with a clear missing/malformed message instead of a traceback.
- `tiers.py` — Groups the tools per task into tiers: a tool joins the tier of the most accurate tool still unplaced when an exact McNemar test over their paired answers, Holm-adjusted, can't tell them apart (p ≥ 0.05). Accuracy ties are broken by tool name so the output does not depend on input order. `finsearch tiers` writes `tiers.json`.
- `board_summary.py` — Turns graded results into the board: accuracy per tool and task, how much it moves between repeats, cost, search latency, failed searches and tokens per tool, and for live filings accuracy by filing age. An answer whose every search failed is left out of accuracy when the failure was ours (our network, credits or rate limit) and counts as wrong when it was the tool's (a server error, timeout or other refusal); both are counted by cause. Cost and agent time cover the same answers as accuracy; what the left-out answers cost is reported apart.
- `live_grade.py` — Live lookup: reads the price out of each tool's results and checks it against the answer key. Failed calls follow the same rule as `board_summary.py`. A failed extraction is ours too: left out of accuracy and extracted again on the next `live-grade`.
- `live_answer_keys.py` — Reads the live lookup answer keys (official stock closes) from a file, Hugging Face, or a fixed test price.
- `live_extract_equity_prompt.txt` — Instructions for reading a stock's closing price out of search results.
- `tests/` — Offline tests for the judge call, board math, the majority grade, tiers, live grading, and answer keys.
