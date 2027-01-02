"""The grader: Claude compares the agent's answer with the reference answer and tolerance.

Claude Opus 5.5 grades Historical and Multi-Hop Lookup; Claude Sonnet 5.5 grades live company filings, with one more
rule (FILINGS_RULES). The judge runs on the Anthropic API (ANTHROPIC_API_KEY), with server-side fallback so a refused
request is answered by the fallback model, or, with JUDGE_BACKEND=bedrock, on Amazon Bedrock (AWS_BEARER_TOKEN_BEDROCK
or the standard AWS credentials, AWS_REGION; install the `bedrock` extra). Same models and prompt on both; Bedrock has
no server-side fallback, so a refusal there is kept as judge_error and re-graded with `rejudge`.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

JUDGE_MODEL = "claude-opus-5-5"
FILINGS_JUDGE_MODEL = "claude-sonnet-5-5"
JUDGE_EFFORT = "medium"
JUDGE_BACKEND = (os.environ.get("JUDGE_BACKEND") or "anthropic").lower()
# Bedrock: model -> (client class name, Bedrock model id). Opus 5.5 is served on the Mantle endpoint.
BEDROCK = {JUDGE_MODEL: ("AnthropicBedrockMantle", "anthropic.claude-opus-5-5"),
           FILINGS_JUDGE_MODEL: ("AnthropicBedrock", "us.anthropic.claude-sonnet-5-5")}
JUDGE_PROMPT = (Path(__file__).parent / "answer_judge_prompt.txt").read_text().rstrip("\n")
FALLBACK_BETA = "server-side-fallback-2026-07-01"
FAILURE_MODES = ("trap_hit", "partial_answer", "precision_tolerance", "wrong_or_missing")

# Filings keys often list a rounded "Also accept" form next to an exact figure with a tight tolerance.
FILINGS_RULES = """
12. Also accept. A value the reference lists after "Also accept" is a correct answer in its own right. Grade a
    candidate value against it with rule 8c (equal at the precision the candidate gives, with at least 3
    significant figures), even when the Tolerance line is tighter: the Tolerance line then applies to the
    reference's main value only. Example: reference "$5,205,814.10 ... Also accept: approximately $5.206 million",
    tolerance "+/-$1": $5.206 million and $5.21 million are correct; $5.2 million is too coarse."""


def needs_api_key() -> bool:
    """True when the judge runs on the Anthropic API, so ANTHROPIC_API_KEY is required."""
    return JUDGE_BACKEND == "anthropic"


def judge_client(model: str = JUDGE_MODEL) -> Any:
    import anthropic

    if JUDGE_BACKEND == "bedrock":
        return getattr(anthropic, BEDROCK[model][0])(aws_region=os.environ.get("AWS_REGION") or "us-east-1",
                                                      max_retries=4)
    if JUDGE_BACKEND != "anthropic":
        raise RuntimeError(f"JUDGE_BACKEND must be anthropic or bedrock, not {JUDGE_BACKEND!r}")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY is not set (see .env.example)")
    return anthropic.Anthropic(max_retries=4)


def parse_judge_payload(text: str) -> dict[str, Any]:
    """The first JSON object that carries a correct/incorrect verdict.

    A reply can mention other braces before that object. Taking the first `{`
    through the last `}` makes a real verdict unreadable.
    """
    decoder = json.JSONDecoder()
    body = text or ""
    index = 0
    while True:
        start = body.find("{", index)
        if start < 0:
            return {}
        try:
            payload, end = decoder.raw_decode(body, start)
        except json.JSONDecodeError:
            index = start + 1
            continue
        if isinstance(payload, dict) and "correct" in payload:
            return payload
        index = end


def judge(client: Any, q: dict[str, Any], candidate: str, model: str = JUDGE_MODEL,
          extra_rules: str = "") -> dict[str, Any]:
    prompt = JUDGE_PROMPT.format(
        question=q["question"], answer=q["answer"], tolerance=q.get("tolerance", ""),
        trap=f"\nTrap (likely wrong answer):\n{q['trap']}\n" if q.get("trap") else "",
        candidate=candidate or "(no answer)", extra_rules=extra_rules,
    )
    t0 = time.perf_counter()
    if JUDGE_BACKEND == "bedrock":
        response = client.messages.create(
            model=BEDROCK[model][1], max_tokens=8000, output_config={"effort": JUDGE_EFFORT},
            messages=[{"role": "user", "content": prompt}],
        )
    else:
        response = client.beta.messages.create(
            model=model, max_tokens=8000, output_config={"effort": JUDGE_EFFORT},
            betas=[FALLBACK_BETA], fallbacks="default",
            messages=[{"role": "user", "content": prompt}],
        )
    latency_ms = int((time.perf_counter() - t0) * 1000)
    base = {"judge_model": model, "judge_served_model": getattr(response, "model", None), "judge_ms": latency_ms,
            "judge_input_tokens": response.usage.input_tokens, "judge_output_tokens": response.usage.output_tokens}
    if response.stop_reason == "refusal":
        return base | {"correct": False, "reason": "judge refused", "judge_error": "refusal"}
    text = "".join(b.text for b in response.content if b.type == "text")
    verdict = parse_judge_payload(text)
    if "correct" not in verdict:
        return base | {"correct": False, "reason": f"unparseable judge output: {text[:200]}", "judge_error": "parse"}
    correct = bool(verdict["correct"])
    mode = verdict.get("failure_mode")
    failure_mode = mode if (not correct and mode in FAILURE_MODES) else None
    return base | {"correct": correct, "reason": str(verdict.get("reason", "")), "failure_mode": failure_mode}
