# OpenFinSearch

Open, independent benchmark of web search APIs for financial research agents: which search API helps an agent answer questions about equities and company filings, including live stock closes. The agent, prompt, search budget and grader stay fixed; only the search API changes. Search APIs measured: Brave, Exa, Firecrawl, Keenable, Nimble, Parallel, Perplexity, SERP, Tako, Tavily, TinyFish and You.com.

**Lab:** [labs.openbenchmarks.com/openfinsearch](https://labs.openbenchmarks.com/openfinsearch)

**Public dataset:** [`openbenchmarks/OB-FinSearch`](https://huggingface.co/datasets/openbenchmarks/OB-FinSearch)

OpenFinSearch was called OB-FinSearch until December 2026. The Hugging Face datasets keep the `OB-FinSearch` names, and old links to this repository redirect here.

Published and maintained by **[Openbenchmarks Labs](https://openbenchmarks.com)**.

## Methodology

The benchmark evaluates search APIs across four financial task types:

- **Historical lookup**: Questions answered from one or two documents, such as a filing and its earnings call. 2 searches.
- **Multi-hop lookup**: Questions that combine figures from three or more documents into a ranking, trend or comparison. 6 searches.
- **Live lookup**: Single-query market-moment questions asking for a stock's official close, graded against verified market answer keys (`--closes`).
- **Live filings**: Questions about company filings published the same day, asked once to each tool with 1 search and graded by the judge.

For historical and multi-hop tasks, the agent receives only the question, date, and search snippets (url, title, snippet, and publication date when the tool returns one) with page fetching disabled (`--mode search`). `judge/answer_judge.py` grades each answer against ground truth within its tolerance, and `judge/board_summary.py` computes accuracy, repeat variance, and cost.

The board grades every answer twice and settles disagreements with a third grading; the final grade is the majority (`judge/majority.py`). Tools are then grouped into tiers per task by an exact paired test over questions against the tier leader, Holm-adjusted (`judge/tiers.py`).

Under the board, two model baselines show what a search API adds: the same agent with no search (`no_search`), and with OpenAI's own web search in place of a search API (`openai_web_search`).

## Tools evaluated

13 search tools (18 setups) configured in [`tools/`](tools/README.md):

`brave`, `epochal`, `exa`, `firecrawl`, `keenable`, `nimble`, `parallel`, `perplexity`, `serp`, `tako`, `tavily`, `tinyfish`, `you`

## Dataset

No question files are committed to this repository.

- **Public split:** Hosted on Hugging Face at [`openbenchmarks/OB-FinSearch`](https://huggingface.co/datasets/openbenchmarks/OB-FinSearch) and downloaded automatically by `finsearch run` (or pass `--data` for a local file or folder).
- **Held-out split:** Private evaluation items used for published leaderboards stay private to prevent contamination.

See [`data/README.md`](data/README.md) for the exact `.jsonl` file names and field schemas.

## Repository structure

- [`data/`](data/README.md): Dataset layout, Hugging Face location, and file schemas (no question files committed).
- [`harness/`](harness/README.md): `finsearch` CLI (`vendors`, `run`, `rejudge`, `summary`, `grade`, `majority`, `tiers`, `latency`, `live-collect`, `live-grade`, `live-filings`), agent loop, model baselines, and search adapters.
- [`tools/`](tools/README.md): One `<tool>.yaml` config per search tool (12 tools, 17 setups).
- [`judge/`](judge/README.md): Answer judge, prompt, majority grading, tiers, and board summary calculations.
- [`benchmark.yaml`](benchmark.yaml): Benchmark contract, scope, and refresh cadence.
- [`AGENTS.md`](AGENTS.md): Entry guide for coding agents.

## Quick start

Run the offline test suite (no API keys required):

```sh
uv venv && uv pip install -e ".[dev]"
.venv/bin/pytest
```

To run against live APIs, copy `.env.example` to `.env`, add your keys, and inspect the `finsearch` CLI:

```sh
cp .env.example .env
.venv/bin/finsearch --help
```

The board's steps, end to end:

```sh
finsearch run --vendors exa_lite,tavily                     # answers, graded once
finsearch grade runs/<stamp> --grading 2                    # every answer graded again
finsearch grade runs/<stamp> --grading 3                    # tiebreak: answers the first two gradings disagree on
finsearch majority runs/<stamp> runs/<stamp>-final          # final grade = majority
finsearch tiers runs/<stamp>-final                          # tiers per task -> tiers.json

finsearch run --vendors no_search                           # model baseline: GPT-6 Luna, no search
finsearch run --vendors no_search,openai_web_search --model gpt-6.3-astra   # GPT-6.3 Astra, no search and native search
```

`openai_web_search` needs the OpenAI API itself (`OPENAI_API_KEY` on api.openai.com).

## Adding or updating a tool

1. Add or edit `tools/<tool>.yaml`. For a new search API, also add `harness/adapters/<tool>.py`, register it in `harness/adapters/__init__.py`, and add its key to `.env.example`.
2. Run `.venv/bin/pytest`.
3. Open a pull request.

## Links

- [Hugging Face dataset](https://huggingface.co/datasets/openbenchmarks/OB-FinSearch)

## Related benchmarks

- [OB-Code-Websearch](https://github.com/openbenchmarks-labs/OB-Code-Websearch): Web search APIs for coding agents ([leaderboard](https://openbenchmarks.com/web-search-for-coding-agents))
- [OB-Company-News](https://github.com/openbenchmarks-labs/OB-Company-News): Company news search and news-index APIs ([leaderboard](https://openbenchmarks.com/company-news))
- [OB-Company-Search-Multi-Turn](https://github.com/openbenchmarks-labs/OB-Company-Search-Multi-Turn): Multi-hop company research agents ([leaderboard](https://openbenchmarks.com/multi-turn-company-search))
- [All OpenBenchmarks leaderboards](https://openbenchmarks.com)

## License

MIT. See [LICENSE](LICENSE).
