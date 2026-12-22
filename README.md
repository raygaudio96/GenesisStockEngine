# Genesis

Genesis checks an investment portfolio against its owner's rules and ranks stocks by fixed,
published measures. Python makes every decision. The model reads the question, picks the check
to run, and explains the result, and code rejects any figure it didn't get from a tool.

It suggests. It never trades.

**Status:** early. The portfolio checks, the question loop and the backtest engine work on
invented data. The backtest hasn't been run on real market data yet, so there is no claim here
about returns. Research notes, evals and the demo page are next.

## Look here first

| File | What it does |
| --- | --- |
| `engine/manager.py` | The portfolio math and the rule checks. No AI. |
| `engine/agent.py` | The tool loop, its limits, and what happens when the model gets it wrong. |
| `engine/figures.py` | Rejects any number the tools didn't return. |
| `research/market.py` | Market history that can't be read past a given day. |
| `research/backtest.py` | Follows a ranking month by month, with costs and failed companies. |
| `research/ledger.py` | Records every version tried. The test years can be used once. |
| `tests/test_research.py` | Each test is a way that backtests usually lie. |

## Run it

```sh
uv sync
uv run pytest
git config core.hooksPath .githooks   # checks for private data before each push
```

The portfolio in this repo is invented. See [SECURITY.md](SECURITY.md) for how it stays that way.

Not financial advice.
