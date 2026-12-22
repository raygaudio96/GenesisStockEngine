"""Follow a ranking month by month, the way a person could have.

Rank at the close on the last trading day of the month. Trade at the close of the next trading
day. Pay a cost on every trade. When a holding stops trading, take its last price and wait for
the next month.

A stock is bought in the top `buy_top` and kept until it leaves the top `keep_top`. The gap
stops the list from churning over tiny changes in rank.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import date
from itertools import pairwise
from statistics import mean, stdev

from research.market import Market, View
from research.ranking import Ranked, Ranking, rank


@dataclass(frozen=True)
class Settings:
    buy_top: int = 20
    keep_top: int = 40
    #: Paid on each side of a trade, as a share of its size.
    cost: float = 0.001
    #: Taken off a holding's last price when it stops trading. Raise it to see how much the
    #: result leans on failed companies having been sold at their last quoted price.
    delisting_loss: float = 0.0

    def __post_init__(self) -> None:
        if not 0 < self.buy_top <= self.keep_top:
            raise ValueError("keep_top can't be smaller than buy_top")


@dataclass(frozen=True)
class Result:
    #: One per trade day, starting at 1.
    days: list[date]
    portfolio: list[float]
    index: list[float]
    #: Average share of the portfolio replaced in a year.
    turnover: float
    holdings: list[list[str]]

    @property
    def years(self) -> float:
        return (self.days[-1] - self.days[0]).days / 365.25


@dataclass(frozen=True)
class Summary:
    portfolio_per_year: float
    index_per_year: float
    volatility: float
    worst_fall: float
    index_worst_fall: float
    turnover: float
    #: How sure we can be that the monthly gap to the index isn't luck. Under 2 is weak.
    t_stat: float


def run(
    market: Market,
    start: date,
    end: date,
    settings: Settings | None = None,
    ranking: Ranking = rank,
) -> Result:
    s = settings or Settings()
    cash, shares = 1.0, dict[str, float]()
    days, portfolio, index = list[date](), list[float](), list[float]()
    holdings, traded = list[list[str]](), 0.0

    for signal_day in market.month_ends(start, end):
        trade_day = market.next_day(signal_day)
        if trade_day is None or trade_day > end:
            break
        prices = {}
        for ticker in list(shares):
            price, gone = market.sale_price(ticker, trade_day)
            if gone:
                cash += shares.pop(ticker) * price * (1 - s.delisting_loss)
            else:
                prices[ticker] = price

        ranked = [r.ticker for r in ranking(market.as_of(signal_day))]
        keep = set(ranked[: s.keep_top])
        for ticker in [t for t in shares if t not in keep]:
            proceeds = shares.pop(ticker) * prices[ticker]
            cash += proceeds * (1 - s.cost)
            traded += proceeds / _worth(cash, shares, prices)

        buys: list[str] = []
        for ticker in ranked[: s.buy_top]:
            if len(shares) + len(buys) >= s.buy_top:
                break
            price, gone = market.sale_price(ticker, trade_day)
            # Picked last night and gone this morning: nobody could have bought it.
            if ticker not in shares and not gone:
                buys.append(ticker)
                prices[ticker] = price
        if buys:
            # Cash is shared evenly, but no new holding starts bigger than an equal share.
            each = min(cash / len(buys), _worth(cash, shares, prices) / s.buy_top)
            for ticker in buys:
                shares[ticker] = each * (1 - s.cost) / prices[ticker]
                cash -= each

        days.append(trade_day)
        portfolio.append(_worth(cash, shares, prices))
        index.append(market.index_on(trade_day))
        holdings.append(sorted(shares))

    if len(days) < 2:
        raise ValueError("the period is too short to test")
    first = index[0]
    result = Result(days, portfolio, [i / first for i in index], 0.0, holdings)
    return Result(days, portfolio, result.index, traded / result.years, holdings)


def _worth(cash: float, shares: dict[str, float], prices: dict[str, float]) -> float:
    return cash + sum(n * prices[t] for t, n in shares.items())


def summarize(result: Result) -> Summary:
    own, index = _changes(result.portfolio), _changes(result.index)
    gaps = [a - b for a, b in zip(own, index, strict=True)]
    spread = stdev(gaps) if len(gaps) > 1 else 0.0
    return Summary(
        portfolio_per_year=per_year(result.portfolio, result.years),
        index_per_year=per_year(result.index, result.years),
        volatility=stdev(own) * math.sqrt(12) if len(own) > 1 else 0.0,
        worst_fall=worst_fall(result.portfolio),
        index_worst_fall=worst_fall(result.index),
        turnover=result.turnover,
        t_stat=mean(gaps) / spread * math.sqrt(len(gaps)) if spread else 0.0,
    )


def per_year(values: list[float], years: float) -> float:
    return float((values[-1] / values[0]) ** (1 / years) - 1)


def worst_fall(values: list[float]) -> float:
    """The deepest drop from a high, as a negative share. Seen monthly, so daily is worse."""
    high, worst = values[0], 0.0
    for value in values:
        high = max(high, value)
        worst = min(worst, value / high - 1)
    return worst


def _changes(values: list[float]) -> list[float]:
    return [b / a - 1 for a, b in pairwise(values)]


def random_ranking(seed: int, like: Ranking = rank) -> Ranking:
    """The same stocks to choose from, in an order drawn once and then kept.

    A new draw each month would trade constantly and lose to its own costs, which would make
    any real ranking look clever.
    """

    def ranking(view: View) -> list[Ranked]:
        def luck(row: Ranked) -> float:
            return random.Random(f"{seed}:{row.ticker}").random()

        return sorted(like(view), key=luck)

    return ranking


def share_of_random_beaten(
    market: Market, result: Result, start: date, end: date, settings: Settings, draws: int = 200
) -> float:
    """How many random portfolios, run through the same steps, this one finished ahead of."""
    final = result.portfolio[-1]
    others = (
        run(market, start, end, settings, random_ranking(seed)).portfolio[-1]
        for seed in range(draws)
    )
    return sum(final > other for other in others) / draws
