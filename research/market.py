"""Market history, read only through the eyes of a given day.

A backtest goes wrong quietly when it uses something nobody knew yet. So the ranking never
touches `Market`. It gets a `View` from `Market.as_of(day)`, and a View can't answer a question
about any later day: not a price, not a filing, not who joined the index next month.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from itertools import pairwise


@dataclass(frozen=True)
class Filing:
    """Twelve months of results as first reported. Later corrections are separate filings."""

    #: The day it became public, not the day the quarter ended.
    filed: date
    gross_profit: float | None
    assets: float | None
    free_cash_flow: float | None


@dataclass(frozen=True)
class Stock:
    ticker: str
    days: Sequence[date]
    #: Price with dividends reinvested and splits removed.
    total_return: Sequence[float]
    market_cap: Sequence[float]
    #: In order of `filed`.
    filings: Sequence[Filing]
    #: Spells in the index, as (first day in, first day out). None means still in.
    spells: Sequence[tuple[date, date | None]]

    def in_index(self, day: date) -> bool:
        return any(start <= day and (end is None or day < end) for start, end in self.spells)


class Market:
    def __init__(self, days: Sequence[date], index: Sequence[float], stocks: list[Stock]) -> None:
        if len(days) != len(index):
            raise ValueError("the index needs one value per trading day")
        self.days = days
        #: The benchmark with dividends reinvested, one value per trading day.
        self.index = index
        self.stocks = {s.ticker: s for s in stocks}

    def as_of(self, day: date) -> View:
        return View(self, day)

    def index_on(self, day: date) -> float:
        return self.index[bisect_right(self.days, day) - 1]

    def next_day(self, day: date) -> date | None:
        i = bisect_right(self.days, day)
        return self.days[i] if i < len(self.days) else None

    def month_ends(self, start: date, end: date) -> list[date]:
        """The last trading day of each full month in the period."""
        inside = [d for d in self.days if start <= d <= end]
        return [a for a, b in pairwise(inside) if (a.year, a.month) != (b.year, b.month)]

    def sale_price(self, ticker: str, day: date) -> tuple[float, bool]:
        """What a holding is worth on `day`, and whether it had stopped trading by then."""
        stock = self.stocks[ticker]
        i = bisect_right(stock.days, day) - 1
        return stock.total_return[i], stock.days[-1] < day


class View:
    """Everything that was public at the close on one day, and nothing else."""

    def __init__(self, market: Market, day: date) -> None:
        self._market = market
        self.day = day

    def members(self) -> list[str]:
        """The index on this day, including companies that failed or were bought later."""
        return sorted(
            t
            for t, s in self._market.stocks.items()
            if s.in_index(self.day) and s.days and s.days[0] <= self.day <= s.days[-1]
        )

    def filing(self, ticker: str) -> Filing | None:
        """The latest one filed before this day. One filed today may have come after the close."""
        filings = self._market.stocks[ticker].filings
        i = bisect_left(filings, self.day, key=lambda f: f.filed)
        return filings[i - 1] if i else None

    def market_cap(self, ticker: str) -> float:
        stock = self._market.stocks[ticker]
        return stock.market_cap[bisect_right(stock.days, self.day) - 1]

    def past_return(self, ticker: str, start_ago: int, end_ago: int) -> float | None:
        """Return from `start_ago` to `end_ago` trading days back, or None without the history."""
        stock = self._market.stocks[ticker]
        now = bisect_right(stock.days, self.day) - 1
        if now - start_ago < 0:
            return None
        return stock.total_return[now - end_ago] / stock.total_return[now - start_ago] - 1
