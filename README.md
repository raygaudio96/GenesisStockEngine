# Genesis

Genesis checks an investment portfolio against its owner's rules and ranks stocks by fixed,
published measures. Python makes every decision. The model reads the question, picks the check
to run, and explains the result, and code rejects any figure it didn't get from a tool.

It suggests. It never trades.

**Status:** early. What works, and what hasn't been shown yet:

| Part | State |
| --- | --- |
| Portfolio checks and the question loop | Working, tested on invented data |
| Live ranking of the largest US companies | Working, on SEC filings and daily prices |
| Research notes from filings | Built. Tested with scripted replies, not yet with a real model |
| Paper portfolios | Built. No picks recorded yet |
| Backtest | Works on invented data. Loads real history, but not yet run on it |
| Evals | Not written |

So there is no claim here about returns, or about how well the notes read a filing.

## Look here first

| File | What it does |
| --- | --- |
| `engine/manager.py` | The portfolio math and the rule checks. No AI. |
| `engine/agent.py` | The tool loop, its limits, and what happens when the model gets it wrong. |
| `engine/figures.py` | Rejects any number the tools didn't return. |
| `engine/notes.py` | The case for and against a stock. Every quote must be in the filing. |
| `sources/sec.py` | Turns raw SEC filings into figures, using only what was known that day. |
| `research/live.py` | Ranks real companies with the same code the backtest uses. |
| `research/paper.py` | Paper picks that can't be backdated or changed quietly. |
| `research/market.py` | Market history that can't be read past a given day. |
| `research/backtest.py` | Follows a ranking month by month, with costs and failed companies. |
| `sources/sharadar.py` | Loads S&P 500 history with failed companies and as-reported figures. |
| `research/history.py` | Runs the backtest on that history and records every run. |
| `research/ledger.py` | Records every version tried. The test years can be used once. |
| `tests/test_research.py` | Each test is a way that backtests usually lie. |

## Run it

```sh
uv sync
uv run pytest
git config core.hooksPath .githooks   # checks for private data before each push
```

The API and demo page, at http://localhost:8000 (`/docs` lists every endpoint):

```sh
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
uv run uvicorn engine.api:app --port 8000
```

The monthly steps, after copying `.env.example` to `.env` and filling it in:

```sh
uv run --env-file .env python -m research.live          # rank the 500 largest
uv run --env-file .env python -m research.paper record  # before the market opens
uv run --env-file .env python -m research.paper report
```

Those steps are free. A third paper portfolio, which drops the picks a research note flags, costs
money for the notes: run `research.paper notes` to see the most it could cost, then
`record --with-notes`. A record keeps whichever way it began.

The backtest on real history needs a [Sharadar](https://sharadar.com) subscription, except for the
first line, which checks the loading on their free sample:

```sh
uv run python -m research.history sample
uv run --env-file .env python -m research.history tuning --note "what this run tries"
uv run --env-file .env python -m research.history test --spend   # once, ever
```

All of that is saved in `data/`, which git ignores: the prices and history are licensed for private
use. The record of backtest runs, `research/runs.jsonl`, holds only summary results.

## What the live ranking leaves out

- Banks, insurers, and other companies that don't report a gross profit or its parts.
- Foreign companies that don't file 10-Ks and 10-Qs.
- Oil producers and insurers whose tagged costs leave out their main ones, unless they state gross
  profit themselves.
- Dividends, in the momentum measure. The backtest includes them.

It takes the largest companies by market value, not the S&P 500's members. Companies also draw
the line around "cost of revenue" differently, so gross profit isn't perfectly comparable.

The portfolio in this repo is invented. See [SECURITY.md](SECURITY.md) for how it stays that way.

Not financial advice.
