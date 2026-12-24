"""The ranking rules: value, quality and momentum, one published measure of each.

They were chosen because they are old, simple and argued about in public, not because they
tested well here. Each stock gets a percentile on each measure, and the score is the plain
average. No weights means no weights to tune.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

from research.market import Filing, View

YEAR = 252
MONTH = 21
#: Older than this and the numbers are stale: the company has stopped reporting.
MAX_FILING_AGE_DAYS = 200


@dataclass(frozen=True)
class Measures:
    #: Free cash flow / market cap.
    value: float
    #: Gross profit / assets (Novy-Marx, 2013).
    quality: float
    #: Return over the past year, skipping the last month (Jegadeesh and Titman, 1993).
    momentum: float


@dataclass(frozen=True)
class Ranked:
    ticker: str
    score: float
    measures: Measures
    #: Where each measure falls among the rest: 0 is lowest, 1 is highest.
    places: Measures | None = None


#: Best first.
Ranking = Callable[[View], list[Ranked]]


def measures_of(
    filing: Filing | None, cap: float, momentum: float | None, day: date
) -> Measures | None:
    """None when any input is missing. Banks report no gross profit, so they are left out."""
    if filing is None or momentum is None or cap <= 0:
        return None
    if (day - filing.filed).days > MAX_FILING_AGE_DAYS:
        return None
    if filing.gross_profit is None or not filing.assets or filing.free_cash_flow is None:
        return None
    return Measures(filing.free_cash_flow / cap, filing.gross_profit / filing.assets, momentum)


def measure(view: View, ticker: str) -> Measures | None:
    momentum = view.past_return(ticker, YEAR, MONTH)
    return measures_of(view.filing(ticker), view.market_cap(ticker), momentum, view.day)


def percentiles(values: dict[str, float]) -> dict[str, float]:
    """0 for the lowest, 1 for the highest. Equal values share the middle of their places."""
    if len(values) < 2:
        return dict.fromkeys(values, 0.5)
    ordered = sorted(values.values())
    places: dict[float, list[int]] = {}
    for place, value in enumerate(ordered):
        places.setdefault(value, []).append(place)
    top = len(ordered) - 1
    return {t: (places[v][0] + places[v][-1]) / 2 / top for t, v in values.items()}


def score(found: dict[str, Measures]) -> list[Ranked]:
    """The backtest and the live list both end here, so they can't drift apart."""
    value = percentiles({t: m.value for t, m in found.items()})
    quality = percentiles({t: m.quality for t, m in found.items()})
    momentum = percentiles({t: m.momentum for t, m in found.items()})
    rows = [
        Ranked(
            t,
            (value[t] + quality[t] + momentum[t]) / 3,
            m,
            Measures(value[t], quality[t], momentum[t]),
        )
        for t, m in found.items()
    ]
    # The ticker breaks ties, so a rerun always gives the same list.
    return sorted(rows, key=lambda r: (-r.score, r.ticker))


def rank(view: View) -> list[Ranked]:
    return score({t: m for t in view.members() if (m := measure(view, t)) is not None})
