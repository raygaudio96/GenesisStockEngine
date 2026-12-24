"""S&P 500 history from Sharadar, failed companies included, for a private backtest.

The licence is personal: the data stays in data/, which git ignores, and is never served or
shown. Without a key, Sharadar's free sample answers with five years of the Dow's companies.
That is enough to prove the loading works, and nothing else.
"""

from __future__ import annotations

import json
import os
import re
import time
from array import array
from bisect import bisect_right
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import httpx2

from research.market import Filing, Market, Stock

BASE = "https://api.sharadar.com/v1.0/data/"
#: Sharadar publishes this one for anyone to try the service.
SAMPLE_KEY = "test-api-key"
#: The companies the free sample covers, less any it turns away.
SAMPLE = (
    "AAPL,AMGN,AMZN,AXP,BA,CAT,CRM,CSCO,CVX,DIS,GS,HD,HON,IBM,JNJ,JPM,KO,MCD,MMM,MRK,MSFT,NKE,"
    "NVDA,PG,SHW,TRV,UNH,V,WMT"
)
FOLDER = Path("data")
PAGE = 10_000
#: Companies per request, few enough that thirty years of quarters fit on a page or two.
BATCH = 50
TRIES = 6
#: Asked to wait longer than this, the day's allowance is gone.
LONGEST_WAIT = 60.0
BENCHMARK = "SPY"
#: Their cost of revenue leaves out their main costs, so gross profit is far too high. The live
#: ranking leaves the same kinds of company out, by the tags in their filings.
COST_IS_PARTIAL = ("Insurance -", "Healthcare Plans", "Oil & Gas E&P", "Oil & Gas Integrated")
#: How far the rebuilt index may differ from Sharadar's own quarter-end lists.
MOST_WRONG = 0.01

Row = dict[str, Any]
Spells = list[tuple[date, date | None]]


class HistoryError(Exception):
    """The history couldn't be fetched, or doesn't add up."""


@dataclass(frozen=True)
class History:
    market: Market
    #: Index members with no prices. Too many, and failed companies may be the ones missing.
    without_prices: list[str]
    #: Share of quarter-end members the rebuilt index gets wrong.
    index_wrong: float


class Sharadar:
    """Every answer is kept on disk, so a stopped download carries on and reruns are identical."""

    def __init__(
        self, key: str | None = None, http: httpx2.Client | None = None, folder: Path = FOLDER
    ) -> None:
        self._key = key or os.environ.get("SHARADAR_API_KEY") or SAMPLE_KEY
        self.is_sample = self._key == SAMPLE_KEY
        # Kept apart, so five years of sample can't pass for the full history.
        self._folder = folder / ("sharadar-sample" if self.is_sample else "sharadar")
        self._http = http or httpx2.Client(timeout=120)

    def rows(self, table: str, name: str, /, **query: str) -> list[Row]:
        saved = self._folder / table / f"{name}.json"
        if saved.exists():
            kept: list[Row] = json.loads(saved.read_text())
            return kept
        found: list[Row] = []
        while True:
            page = self._page(table, {**query, "offset": str(len(found))})
            found += page
            if len(page) < PAGE:
                break
        saved.parent.mkdir(parents=True, exist_ok=True)
        partial = saved.with_suffix(".part")
        partial.write_text(json.dumps(found))
        partial.replace(saved)
        return found

    def _page(self, table: str, query: dict[str, str]) -> list[Row]:
        params = {**query, "format": "json", "limit": str(PAGE)}
        for attempt in range(TRIES):
            try:
                reply = self._http.get(
                    BASE + table, params=params, headers={"x-api-key": self._key}
                )
            except httpx2.HTTPError as error:
                raise HistoryError(f"{type(error).__name__} from Sharadar") from error
            if reply.status_code == 429:
                wait = float(reply.headers.get("Retry-After") or 2**attempt)
                if wait > LONGEST_WAIT:
                    raise HistoryError("Sharadar's daily limit is reached. Run it again tomorrow.")
                time.sleep(wait)
                continue
            if reply.status_code != 200:
                raise HistoryError(f"Sharadar answered {table} with status {reply.status_code}")
            if "X-Sharadar-Date-Clamped" in reply.headers:
                raise HistoryError(f"Sharadar cut the dates of {table} short")
            rows: list[Row] = reply.json()["data"]
            return rows
        raise HistoryError("still over Sharadar's limit after waiting")

    # -- the market ----------------------------------------------------------------------------

    def history(self) -> History:
        if self.is_sample:
            changes = self.rows("sp500", "changes", ticker=SAMPLE, sort="date.asc")
        else:
            changes = self.rows("sp500", "changes", sort="date.asc")
        spells = index_spells(changes)
        wrong = share_wrong(spells, changes)
        if wrong > MOST_WRONG:
            raise HistoryError(f"{wrong:.1%} of the rebuilt index doesn't match Sharadar's lists")

        tickers = sorted(spells)
        batches = [tickers[i : i + BATCH] for i in range(0, len(tickers), BATCH)]
        about: dict[str, Row] = {}
        reports: dict[str, list[Row]] = {}
        for batch in batches:
            these, name = ",".join(batch), batch[0]
            for row in self.rows("tickers", name, ticker=these, table="stocks"):
                about[row["ticker"]] = row
            # As first reported, over the past twelve months.
            for row in self.rows(
                "fundamentals",
                name,
                ticker=these,
                dimension="ART",
                sort="datekey.asc",
                fields="ticker,datekey,reportperiod,gp,cor,assets,fcf,fxusd",
            ):
                reports.setdefault(row["ticker"], []).append(row)

        def stock(ticker: str) -> Stock | None:
            prices = self.rows(
                "stocks", ticker, ticker=ticker, sort="date.asc", fields="date,closeadj"
            )
            caps = self.rows(
                "daily", ticker, ticker=ticker, sort="date.asc", fields="date,marketcap"
            )
            industry = about.get(ticker, {}).get("industry") or ""
            return make_stock(ticker, prices, caps, reports.get(ticker, []), industry, spells)

        spells = one_class_each(spells, about)
        with ThreadPoolExecutor(4) as pool:
            made = dict(zip(tickers, pool.map(stock, tickers), strict=True))
        index = self.rows(
            "funds", BENCHMARK, ticker=BENCHMARK, sort="date.asc", fields="date,closeadj"
        )
        days = [date.fromisoformat(r["date"]) for r in index]
        levels = [_number(r["closeadj"]) or 0.0 for r in index]
        if not days or min(levels) <= 0:
            raise HistoryError("the benchmark has missing prices")
        return History(
            Market(days, levels, [s for s in made.values() if s]),
            [t for t, s in made.items() if s is None],
            wrong,
        )


def _number(value: Any) -> float | None:
    return None if value in (None, "", "N/A") else float(value)


def make_stock(
    ticker: str,
    prices: Iterable[Row],
    caps: Iterable[Row],
    reports: Iterable[Row],
    industry: str,
    spells: dict[str, Spells],
) -> Stock | None:
    """None without prices. A day before the first known market value counts as zero."""
    days: list[date] = []
    closes = array("d")
    for row in prices:
        close = _number(row["closeadj"])
        if close is not None and close > 0:
            days.append(date.fromisoformat(row["date"]))
            closes.append(close)
    if not days:
        return None
    known = [(date.fromisoformat(r["date"]), c) for r in caps if (c := _number(r["marketcap"]))]
    cap_days = [d for d, _ in known]
    sizes = array("d")
    for day in days:
        i = bisect_right(cap_days, day)
        sizes.append(known[i - 1][1] * 1e6 if i else 0.0)  # reported in millions
    ordered = sorted(reports, key=lambda r: (r["datekey"], r["reportperiod"]))
    filings = [filing(r, industry) for r in ordered]
    return Stock(ticker, days, closes, sizes, filings, spells[ticker])


def filing(row: Row, industry: str) -> Filing:
    """Sharadar gives a company with no cost of revenue, such as a bank, all of its revenue as
    gross profit. That would put banks at the top for quality, so it counts as not reported.
    """
    gross = _number(row["gp"])
    if not _number(row["cor"]) or industry.startswith(COST_IS_PARTIAL):
        gross = None
    free, rate = _number(row["fcf"]), _number(row.get("fxusd")) or 1.0
    return Filing(
        date.fromisoformat(row["datekey"]),
        gross,
        _number(row["assets"]),
        None if free is None else free / rate,
    )


# -- who was in the index -----------------------------------------------------------------------


def index_spells(changes: list[Row]) -> dict[str, Spells]:
    """When each company was in the index, from the dated changes.

    The quarter-end lists fill in only what the changes can't say: who was already in when the
    lists begin.
    """
    lists = [r for r in changes if r["action"] == "historical"]
    if not lists:
        raise HistoryError("no index lists")
    begins = min(r["date"] for r in lists)
    already = {r["ticker"] for r in lists if r["date"] == begins}
    moves: dict[str, list[tuple[str, bool]]] = {t: [] for t in already}
    for r in changes:
        # Changes up to the first list are already in it.
        if r["action"] in ("added", "removed") and r["date"] > begins:
            moves.setdefault(r["ticker"], []).append((r["date"], r["action"] == "added"))
    found: dict[str, Spells] = {}
    for ticker, dated in moves.items():
        start = date.fromisoformat(begins) if ticker in already else None
        spells: Spells = []
        # Out before in, for a company that did both on one day.
        for day, joined in sorted(dated):
            if joined:
                start = start or date.fromisoformat(day)
            elif start:
                spells.append((start, date.fromisoformat(day)))
                start = None
        if start:
            spells.append((start, None))
        if spells:
            found[ticker] = spells
    return found


def _inside(spells: Spells, day: date) -> bool:
    return any(start <= day and (end is None or day < end) for start, end in spells)


def share_wrong(spells: dict[str, Spells], changes: list[Row]) -> float:
    """How often the spells disagree with the quarter-end lists, either way."""
    lists: dict[str, set[str]] = {}
    for r in changes:
        if r["action"] == "historical":
            lists.setdefault(r["date"], set()).add(r["ticker"])
    wrong = 0
    for text, listed in lists.items():
        day = date.fromisoformat(text)
        wrong += len(listed ^ {t for t, s in spells.items() if _inside(s, day)})
    return wrong / sum(len(listed) for listed in lists.values())


def one_class_each(spells: dict[str, Spells], about: dict[str, Row]) -> dict[str, Spells]:
    """Drop a second share class while the main one is in, or Alphabet could be bought twice."""

    def company(ticker: str) -> str:
        found = re.search(r"CIK=(\d+)", about.get(ticker, {}).get("secfilings") or "")
        return found[1] if found else ticker

    def second(ticker: str) -> bool:
        return "Secondary Class" in (about.get(ticker, {}).get("category") or "")

    main: dict[str, Spells] = {}
    for ticker, own in spells.items():
        if not second(ticker):
            main.setdefault(company(ticker), []).extend(own)
    kept = {}
    for ticker, own in spells.items():
        for spell in main.get(company(ticker), []) if second(ticker) else []:
            own = _without(own, spell)
        kept[ticker] = own
    return kept


def _without(spells: Spells, cut: tuple[date, date | None]) -> Spells:
    left: Spells = []
    for start, end in spells:
        before = (start, min(end or date.max, cut[0]))
        if before[0] < before[1]:
            left.append(before)
        if cut[1] and (end is None or cut[1] < end):
            left.append((max(start, cut[1]), end))
    return left
