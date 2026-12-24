"""Rank real companies today, with the same rules the backtest uses.

    uv run --env-file .env python -m research.live

Takes the largest US-listed companies that file 10-Ks and 10-Qs, from the SEC's list, and
writes data/ranking.json, which git ignores. Two differences from the backtest, both from
using free data: size stands in for S&P 500 membership, and momentum leaves out dividends.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

from engine.stocks import Measure, Snapshot, StockRow, save_snapshot
from research.market import Filing
from research.ranking import MAX_FILING_AGE_DAYS, MONTH, YEAR, Measures, measures_of, score
from sources import sec
from sources.prices import PriceError, Prices
from sources.sec import Company, Facts, Sec, SecError

NEW_YORK = ZoneInfo("America/New_York")
#: A market value this far from the float the company itself reported means the share count is
#: in the wrong units, or counts a different class of share.
FLOAT_RANGE = (0.1, 30.0)

Splits = dict[str, list[tuple[date, float]]]


@dataclass(frozen=True)
class Found:
    company: Company
    market_cap: float
    filing: Filing | None


def look_up(company: Company, facts: Facts, price: float, splits: Splits, day: date) -> Found | str:
    """The company's size and latest filing, or why it can't be placed."""
    counted = sec.share_count(facts)
    if counted is None:
        return "no share count"
    shares, counted_on = counted
    if (day - counted_on).days > MAX_FILING_AGE_DAYS:
        return "no recent filing"
    for split_day, ratio in splits.get(company.ticker, []):
        if counted_on < split_day <= day:
            shares *= ratio
    cap = shares * price
    reported = sec.public_float(facts)
    if reported and not FLOAT_RANGE[0] <= cap / reported <= FLOAT_RANGE[1]:
        return "share count doesn't fit the company's size"
    known = [f for f in sec.twelve_months(facts, last=4) if f.filed < day]
    return Found(company, cap, known[-1] if known else None)


def build(source: Sec, prices: Prices, today: date, count: int = 500) -> Snapshot:
    days = prices.trading_days(today)
    if len(days) <= YEAR:
        raise PriceError("less than a year of prices")
    day = days[-1]
    now = prices.closes(day)
    month_ago, year_ago = prices.closes(days[-1 - MONTH]), prices.closes(days[-1 - YEAR])
    if not (now and month_ago and year_ago):
        raise PriceError("a day of prices came back empty")
    splits = prices.splits(day - timedelta(days=MAX_FILING_AGE_DAYS), day)

    # Look past `count`, because some of the SEC's list can't be sized.
    companies = [c for c in source.companies()[: count * 3 // 2] if c.ticker in now]

    def fetch(company: Company) -> Found | str:
        try:
            facts = source.facts(company.cik)
        except SecError:
            return "no figures from the SEC"
        return look_up(company, facts, now[company.ticker], splits, day)

    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(fetch, companies))

    unsized = Counter(r for r in results if isinstance(r, str))
    largest = sorted((r for r in results if isinstance(r, Found)), key=lambda f: -f.market_cap)
    largest = largest[:count]
    left_out: Counter[str] = Counter()
    measured: dict[str, Measures] = {}
    for f in largest:
        t = f.company.ticker
        momentum = month_ago[t] / year_ago[t] - 1 if t in month_ago and t in year_ago else None
        found = measures_of(f.filing, f.market_cap, momentum, day)
        if found:
            measured[t] = found
        else:
            left_out[_missing(f.filing, momentum)] += 1

    by_ticker = {f.company.ticker: f for f in largest}
    rows = []
    for place, r in enumerate(score(measured), 1):
        f, at = by_ticker[r.ticker], r.places
        assert f.filing is not None and at is not None
        rows.append(
            StockRow(
                rank=place,
                ticker=r.ticker,
                name=f.company.name,
                cik=f.company.cik,
                score=round(r.score * 100),
                value=_shown(r.measures.value, at.value),
                quality=_shown(r.measures.quality, at.quality),
                momentum=_shown(r.measures.momentum, at.momentum),
                market_cap=round(f.market_cap),
                filed=f.filing.filed,
            )
        )
    return Snapshot(
        as_of=day,
        made_at=datetime.now(UTC),
        source="live",
        considered=len(largest),
        left_out=dict(left_out + unsized),
        rows=rows,
    )


def _shown(value: float, place: float) -> Measure:
    return Measure(percent=round(value * 100, 1), place=round(place * 100))


def _missing(filing: Filing | None, momentum: float | None) -> str:
    if momentum is None:
        return "less than a year of prices"
    if filing is None:
        return "no recent filing"
    if filing.gross_profit is None:
        return "no gross profit reported (banks, insurers and some others)"
    return "no free cash flow reported" if filing.free_cash_flow is None else "no recent filing"


def last_finished_day(now: datetime) -> date:
    """Prices for a day are final some time after the close, so today counts from 6 PM."""
    local = now.astimezone(NEW_YORK)
    return local.date() if local.hour >= 18 else local.date() - timedelta(days=1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Rank the largest US companies today.")
    parser.add_argument("--companies", type=int, default=500)
    count = parser.parse_args().companies
    try:
        snapshot = build(Sec(), Prices(), last_finished_day(datetime.now(UTC)), count)
    except (PriceError, SecError) as error:
        print(f"No ranking made: {error}", file=sys.stderr)
        return 1
    path = save_snapshot(snapshot)
    print(f"{len(snapshot.rows)} of {snapshot.considered} ranked as of {snapshot.as_of}: {path}")
    for reason, n in sorted(snapshot.left_out.items(), key=lambda item: -item[1]):
        print(f"  left out, {reason}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
