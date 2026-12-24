"""Run the backtest on real history, and record every run.

    uv run python -m research.history sample                       # free, no key
    uv run --env-file .env python -m research.history tuning --note "first try"
    uv run --env-file .env python -m research.history test --spend --note "final"

The sample is today's Dow over the past five years: winners only, and inside the test years.
Its returns would say nothing honest and would give the test away, so they are never shown.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

from research.backtest import Settings, Summary, run, share_of_random_beaten, summarize
from research.ledger import PERIODS, Ledger, Period, SpentError
from research.market import Market
from research.ranking import rank
from sources.sharadar import History, HistoryError, Sharadar

LEDGER = Path("research/runs.jsonl")
#: Losing more index members than this could mean losing the ones that failed.
MOST_WITHOUT_PRICES = 0.02


def check_covers(history: History, start: date, end: date) -> None:
    """Refuse a history that would quietly test less than it claims to."""
    market, missing = history.market, history.without_prices
    if (market.days[0].year, market.days[0].month) > (start.year, start.month):
        raise HistoryError(f"prices start {market.days[0]}, after the period does")
    if market.days[-1] < end and (end - market.days[-1]).days > 31:
        raise HistoryError(f"prices stop {market.days[-1]}, before the period does")
    share = len(missing) / (len(missing) + len(market.stocks))
    if share > MOST_WITHOUT_PRICES:
        raise HistoryError(f"{share:.1%} of index members have no prices")


def coverage(market: Market) -> str:
    """How many members could be ranked at each year's end. Counts only, no returns."""
    lines = ["month end    in index  ranked"]
    ends = market.month_ends(market.days[0], market.days[-1])
    for day in [d for d in ends if d.month == 12] or ends[-1:]:
        view = market.as_of(day)
        lines.append(f"{day}  {len(view.members()):8}  {len(rank(view)):6}")
    return "\n".join(lines)


def report(summary: Summary, beaten: float) -> str:
    return "\n".join(
        [
            f"Ranking           {summary.portfolio_per_year:+.1%} a year",
            f"Index             {summary.index_per_year:+.1%} a year",
            f"Worst fall        {summary.worst_fall:.1%} (index {summary.index_worst_fall:.1%})",
            f"Replaced a year   {summary.turnover:.0%}",
            f"t-stat            {summary.t_stat:.2f} (under 2 is weak)",
            f"Random beaten     {beaten:.0%}",
        ]
    )


def run_period(history: History, period: Period, ledger: Ledger, note: str) -> str:
    settings, (start, end) = Settings(), PERIODS[period]
    ledger.check(period, settings)
    check_covers(history, start, end)
    result = run(history.market, start, end, settings)
    summary = summarize(result)
    beaten = share_of_random_beaten(history.market, result, start, end, settings)
    ledger.add(period, settings, summary, beaten, note)
    return report(summary, beaten)


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backtest the ranking on real history.")
    parser.add_argument("period", choices=["sample", *PERIODS])
    parser.add_argument("--note", default="", help="what this run is trying")
    parser.add_argument("--spend", action="store_true", help="use up the one run on the test years")
    chosen = parser.parse_args(arguments)
    period, ledger = chosen.period, Ledger(LEDGER)
    try:
        if period == "sample":
            history = Sharadar("test-api-key").history()
            print(coverage(history.market))
            print("The sample proves the loading works. It can't show whether the ranking does.")
            return 0
        if period == "test" and not chosen.spend:
            raise SpentError("The test years can be used once. Add --spend if this is the one.")
        source = Sharadar()
        if source.is_sample:
            raise HistoryError("SHARADAR_API_KEY isn't set, and the free sample can't test this")
        ledger.check(period, Settings())
        history = source.history()
        print(coverage(history.market))
        print(run_period(history, period, ledger, chosen.note))
    except (HistoryError, SpentError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
