"""An invented stock market, for proving the test itself works.

`edge` is how much good companies really outperform here. At zero, the ranking has nothing to
find and a correct backtest must say so. Above zero, it must find it. Real data can't check
that, because nobody knows the right answer.
"""

from __future__ import annotations

import math
import random
from datetime import date, timedelta
from itertools import pairwise

from research.market import Filing, Market, Stock


def trading_days(start: date, years: int) -> list[date]:
    every = (start + timedelta(days=i) for i in range(int(years * 365.25)))
    return [d for d in every if d.weekday() < 5]


def invented_market(
    *, edge: float = 0.0, stocks: int = 120, years: int = 10, seed: int = 1
) -> Market:
    rng = random.Random(seed)
    days = trading_days(date(2000, 1, 3), years)
    market_moves = [rng.gauss(0.0003, 0.01) for _ in days]
    made = [_stock(f"S{i:03d}", days, market_moves, edge, rng) for i in range(stocks)]

    # The index holds an equal amount of every member, rebalanced daily.
    index, level = [1.0], 1.0
    prices = [dict(zip(s.days, s.total_return, strict=True)) for s in made]
    for before, today in pairwise(days):
        moves = [p[today] / p[before] - 1 for p in prices if today in p and before in p]
        level *= 1 + sum(moves) / len(moves)
        index.append(level)
    return Market(days, index, made)


def _stock(
    ticker: str, days: list[date], market_moves: list[float], edge: float, rng: random.Random
) -> Stock:
    goodness = rng.gauss(0, 1)
    # One in six stops trading part way through.
    life = rng.randrange(400, len(days)) if rng.random() < 1 / 6 else len(days)
    price, prices = 100.0, []
    for move in market_moves[:life]:
        price *= math.exp(move + goodness * edge / 252 + rng.gauss(0, 0.015))
        prices.append(price)

    shares, filings = 1e7, []
    for i in range(0, life, 63):
        # What it reports hints at how good it is, with plenty of noise.
        quality = 0.3 + 0.08 * goodness + rng.gauss(0, 0.05)
        yield_ = 0.05 + 0.015 * goodness + rng.gauss(0, 0.02)
        filings.append(Filing(days[i], quality * 1e9, 1e9, yield_ * prices[i] * shares))
    return Stock(
        ticker, days[:life], prices, [p * shares for p in prices], filings, [(days[0], None)]
    )
