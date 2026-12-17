"""The fixed parts of the benchmark: models, search budgets, prices and defaults.

The reference board is produced with exactly these settings. Change them and your numbers are no longer
comparable with the board.
"""

from __future__ import annotations

import os
from datetime import date

from judge.answer_judge import FILINGS_JUDGE_MODEL, JUDGE_MODEL

CONFIGS = {"historical-lookup": "single", "multi-hop-lookup": "multi"}   # dataset config -> search class
LOOKUPS = {"historical": "single", "multi_hop": "multi"}                 # row `lookup` -> search class

# One budget per search class.
# mode "search" (the board): searches only. mode "search_fetch": adds a page-fetch budget.
# The env overrides let a run name a different model; costs are always priced as the reference model.
REFERENCE_MODELS = {"single": ("gpt-6-luna", "high"), "multi": ("gpt-6-luna", "high")}


def dataset_repo() -> str:
    """Hugging Face dataset repo holding the public sample. Read on each call so a .env loaded by the CLI applies."""
    return os.environ.get("FINSEARCH_DATASET_REPO", "openbenchmarks/OB-FinSearch")


def class_models() -> dict[str, tuple[str, str]]:
    """The agent model per search class. Read on each call so a .env loaded by the CLI applies."""
    return {
        "single": (os.environ.get("FINSEARCH_SINGLE_MODEL", "gpt-6-luna"), "high"),
        "multi": (os.environ.get("FINSEARCH_MULTI_MODEL", "gpt-6-luna"), "high"),
    }
# --model: one agent model for every question, at its effort. The model baselines under the board run GPT-6 Luna (the
# board's model) and GPT-6.3 Astra; a --model run is priced as that model.
MODEL_EFFORT = {"gpt-6-luna": "high", "gpt-6.3-astra": "high"}
BUDGETS = {
    "search": {"single": ("single_s2", 2, 0), "multi": ("multi_s6", 6, 0)},
    "search_fetch": {"single": ("single_s2_f2", 2, 2), "multi": ("multi_s6_f10", 6, 10)},
}
LIVE_FILINGS_BUDGET = ("live_filings_s1", 1, 0)   # live filings: (config, searches, fetches) on the single model
MAX_RESULTS = 10            # results asked of the search API per call
FETCH_MAX_CHARS = 30_000    # page text handed to the agent per fetch
SAFETY_MAX_TURNS = 24       # turns are not budgeted; this only stops a runaway loop

# Date the agent is told is "today": the day the run starts. A resumed run keeps its original date.
DEFAULT_TODAY = date.today().isoformat()
DEFAULT_REPEATS = 3

# USD per million tokens: (uncached input, cached input, output). Used for the cost columns only.
# GPT-6.3 Astra: OpenAI Standard, up to 272K input tokens (developers.openai.com/api/docs/models/gpt-6.3-astra).
PRICES = {
    "gpt-5.6-sol": (4.0, 0.2, 20.0),
    "gpt-5.6-luna": (0.2, 0.02, 1.2),
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-6.3-astra": (8.0, 0.40, 40.0),
    JUDGE_MODEL: (4.0, 4.0, 20.0),
    FILINGS_JUDGE_MODEL: (2.0, 2.0, 10.0),
}


def class_setup(mode: str, model: str = "") -> dict[str, dict]:
    """Each class's budget and model. model (--model, a MODEL_EFFORT key) replaces both classes' model and is priced
    as itself; without it the classes keep class_models(), priced as the reference model."""
    if model and model not in MODEL_EFFORT:
        raise ValueError(f"--model must be one of {', '.join(MODEL_EFFORT)}")
    models = class_models()
    return {cls: {"config": cfg, "searches": s, "fetches": f,
                  "model": model or models[cls][0], "effort": MODEL_EFFORT[model] if model else models[cls][1],
                  "price_model": model or REFERENCE_MODELS[cls][0]}
            for cls, (cfg, s, f) in BUDGETS[mode].items()}


def llm_cost(model: str, input_tokens: int, cached: int, output_tokens: int) -> float:
    unc, cac, out = PRICES.get(model, (0.0, 0.0, 0.0))
    return ((input_tokens - cached) * unc + cached * cac + output_tokens * out) / 1e6


# Untimed search sent to each tool before a run, so its connection is open before the first timed
# call. Not a benchmark question, so no tool has an answer to one cached.
WARM_UP_QUERY = "public library opening hours"
