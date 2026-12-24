"""Company filings from SEC EDGAR. Free, no key, and dated by the day each one became public.

Two jobs:
  twelve_months()  turns a company's reported facts into the `Filing`s the ranking reads
  sections()       pulls the parts of a report that the research note reads
"""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import date, timedelta
from html.parser import HTMLParser
from typing import Any

import httpx2

from research.market import Filing

#: The SEC allows ten requests a second.
MIN_GAP_SECONDS = 0.125
REPORTS = ("10-K", "10-Q")

REVENUE = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet",
)
COST = ("CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold")
OPERATING_CASH = (
    "NetCashProvidedByUsedInOperatingActivities",
    "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
)
SPENDING = (
    "PaymentsToAcquirePropertyPlantAndEquipment",
    "PaymentsToAcquireProductiveAssets",
    "PaymentsToAcquireOtherPropertyPlantAndEquipment",
)
SHARES = (
    "WeightedAverageNumberOfDilutedSharesOutstanding",
    "WeightedAverageNumberOfSharesOutstandingBasic",
)
#: Insurers and oil producers tag only part of their costs as cost of revenue: medical claims
#: and drilling sit on other lines. Revenue less that cost would be far too high, so companies
#: reporting any of these only count when they state gross profit themselves.
COST_IS_PARTIAL = (
    "PolicyholderBenefitsAndClaimsIncurredNet",
    "PolicyholderBenefitsAndClaimsIncurredHealthCare",
    "BenefitsLossesAndExpenses",
    "ExplorationExpense",
)

Facts = dict[str, Any]


class SecError(Exception):
    """The SEC didn't have it, or it wasn't in a shape that can be read."""


@dataclass(frozen=True)
class Company:
    cik: int
    ticker: str
    name: str


@dataclass(frozen=True)
class Report:
    form: str
    filed: date
    accession: str
    url: str


class Sec:
    def __init__(self, http: httpx2.Client | None = None) -> None:
        # The SEC asks automated callers for a contact. Set your own; none is built in.
        contact = os.environ.get("SEC_CONTACT", "contact@example.com")
        self._http = http or httpx2.Client(timeout=40, follow_redirects=True)
        self._headers = {"User-Agent": f"genesis-stock-engine {contact}"}
        self._lock = threading.Lock()
        self._next = 0.0

    def _get(self, url: str) -> httpx2.Response:
        with self._lock:
            wait = self._next - time.monotonic()
            self._next = max(time.monotonic(), self._next) + MIN_GAP_SECONDS
        if wait > 0:
            time.sleep(wait)
        try:
            reply = self._http.get(url, headers=self._headers)
            reply.raise_for_status()
        except httpx2.HTTPError as error:
            raise SecError(f"{type(error).__name__} from the SEC") from error
        return reply

    def companies(self) -> list[Company]:
        """One row per company, its main share class first. The SEC lists the largest first."""
        rows = self._get("https://www.sec.gov/files/company_tickers.json").json().values()
        found: dict[int, Company] = {}
        for row in rows:
            ticker = str(row["ticker"]).upper().replace("-", ".")
            found.setdefault(row["cik_str"], Company(row["cik_str"], ticker, row["title"]))
        return list(found.values())

    def facts(self, cik: int) -> Facts:
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
        facts: Facts = self._get(url).json().get("facts", {})
        return facts

    def latest(self, cik: int, forms: tuple[str, ...] = REPORTS) -> Report:
        url = f"https://data.sec.gov/submissions/CIK{cik:010d}.json"
        recent = self._get(url).json()["filings"]["recent"]
        for i, form in enumerate(recent["form"]):
            if form in forms:
                accession = recent["accessionNumber"][i]
                folder = f"https://www.sec.gov/Archives/edgar/data/{cik}/"
                return Report(
                    form,
                    date.fromisoformat(recent["filingDate"][i]),
                    accession,
                    folder + f"{accession.replace('-', '')}/{recent['primaryDocument'][i]}",
                )
        raise SecError(f"no {' or '.join(forms)} on file")

    def text(self, report: Report) -> str:
        return plain_text(self._get(report.url).text)


# -- figures -------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Row:
    start: date | None
    end: date
    value: float
    filed: date
    accession: str

    @property
    def days(self) -> int:
        return (self.end - self.start).days if self.start else 0


def _rows(facts: Facts, concept: str, unit: str = "USD") -> list[_Row]:
    raw = facts.get("us-gaap", {}).get(concept, {}).get("units", {}).get(unit, [])
    return [
        _Row(
            date.fromisoformat(r["start"]) if r.get("start") else None,
            date.fromisoformat(r["end"]),
            float(r["val"]),
            date.fromisoformat(r["filed"]),
            r["accn"],
        )
        for r in raw
        if str(r.get("form", "")).removesuffix("/A") in REPORTS
    ]


def _near(a: date, b: date, days: int = 10) -> bool:
    return abs((a - b).days) <= days


def _year_to(rows: list[_Row], end: date) -> float | None:
    """Twelve months ending on `end`: a full year, or the last one rolled forward.

    A quarterly report gives the year so far, so: last full year, plus this year so far, less
    the same stretch of last year.
    """
    rows = sorted(rows, key=lambda r: r.filed, reverse=True)  # what was believed latest
    ending = [r for r in rows if r.end == end and r.start]
    full = next((r for r in ending if 350 <= r.days <= 380), None)
    if full:
        return full.value
    so_far = max((r for r in ending if r.days < 350), key=lambda r: r.days, default=None)
    if so_far is None or so_far.start is None:
        return None
    began = so_far.start
    year = next(
        (r for r in rows if 350 <= r.days <= 380 and _near(r.end, began - timedelta(days=1))), None
    )
    before = next(
        (
            r
            for r in rows
            if abs(r.days - so_far.days) <= 10 and _near(r.end, end - timedelta(days=365))
        ),
        None,
    )
    return year.value + so_far.value - before.value if year and before else None


def _first(facts: Facts, concepts: tuple[str, ...], end: date, filed: date) -> float | None:
    for concept in concepts:
        value = _year_to([r for r in _rows(facts, concept) if r.filed <= filed], end)
        if value is not None:
            return value
    # Some companies use one tag in the annual report and another in the quarterlies.
    pooled = [r for concept in concepts for r in _rows(facts, concept) if r.filed <= filed]
    return _year_to(pooled, end)


def _cost_is_partial(facts: Facts, end: date) -> bool:
    recent = end - timedelta(days=400)
    return any(r.end >= recent for concept in COST_IS_PARTIAL for r in _rows(facts, concept))


def twelve_months(facts: Facts, last: int | None = None) -> list[Filing]:
    """Each report's trailing year, using only what had been filed by that day."""
    assets = _rows(facts, "Assets")
    newest: dict[str, _Row] = {}
    for row in assets:
        if row.accession not in newest or row.end > newest[row.accession].end:
            newest[row.accession] = row
    reports = sorted(newest.values(), key=lambda r: (r.filed, r.end))
    filings = []
    for r in reports[-last:] if last else reports:
        gross = _first(facts, ("GrossProfit",), r.end, r.filed)
        if gross is None and not _cost_is_partial(facts, r.end):
            revenue = _first(facts, REVENUE, r.end, r.filed)
            cost = _first(facts, COST, r.end, r.filed)
            if revenue is not None and cost is not None and 0 < cost < revenue:
                gross = revenue - cost
        cash = _first(facts, OPERATING_CASH, r.end, r.filed)
        spent = _first(facts, SPENDING, r.end, r.filed)
        free = cash - spent if cash is not None and spent is not None else None
        filings.append(Filing(r.filed, gross, r.value, free))
    return filings


def share_count(facts: Facts) -> tuple[float, date] | None:
    """Average shares over the latest period, diluted if reported, and the day it was filed."""
    rows = next((found for c in SHARES if (found := _rows(facts, c, "shares"))), [])
    if not rows:
        return None
    end = max(r.end for r in rows)
    row = min((r for r in rows if r.end == end), key=lambda r: (r.days, -r.filed.toordinal()))
    return row.value, row.filed


def public_float(facts: Facts) -> float | None:
    raw = facts.get("dei", {}).get("EntityPublicFloat", {}).get("units", {}).get("USD", [])
    return float(max(raw, key=lambda r: r["end"])["val"]) if raw else None


# -- the words -----------------------------------------------------------------------------

_BLOCKS = {"p", "div", "tr", "li", "table", "br", "h1", "h2", "h3", "h4", "h5", "h6"}
_VOID = {"br", "hr", "img", "input", "meta", "link", "col", "area", "base", "wbr"}


class _Text(HTMLParser):
    """Visible text only. Anything hidden from a reader is hidden from the model too."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._hidden: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _BLOCKS:
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append(" ")
        if tag in _VOID:
            return
        style = (dict(attrs).get("style") or "").replace(" ", "").lower()
        hides = tag in ("script", "style", "ix:header") or "display:none" in style
        if self._hidden or hides:
            self._hidden.append(tag)

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _BLOCKS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._hidden:
            while self._hidden.pop() != tag:
                pass
        if tag in _BLOCKS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._hidden:
            self.parts.append(data)


def plain_text(html: str) -> str:
    parser = _Text()
    parser.feed(html)
    lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
    return "\n".join(line for line in lines if line)


_RISKS = (r"item\s*1a\b[\s.:\u2014-]*risk\s+factors", r"item\s*(?:1b|1c|2)\b")
_RESULTS = {
    "10-K": (r"item\s*7\b[\s.:\u2014-]*management", r"item\s*(?:7a|8)\b"),
    "10-Q": (r"item\s*2\b[\s.:\u2014-]*management", r"item\s*(?:3|4)\b"),
}
#: Some companies, such as Colgate, title the discussion but leave out its item number.
_UNNUMBERED = (
    r"management.s\s+discussion\s+and\s+analysis\b.{0,80}$",
    r"(?:quantitative\s+and\s+qualitative\s+disclosures?\s+about\s+(?:market\s+)?risk"
    r"|controls\s+and\s+procedures|part\s+ii\b|item\s*(?:3|4|7a|8)\b).{0,80}$",
)
#: Shorter than this is a table of contents or a pointer to another document.
_SHORTEST = 2_000


def _between(text: str, start: str, end: str, must_end: bool = False) -> str | None:
    """The longest stretch between the two headings, which skips the table of contents.

    With `must_end`, a stretch with no closing heading is dropped instead of running to the
    end of the report, where it would take in other sections.
    """
    ends = [m.start() for m in re.finditer(rf"^{end}", text, re.I | re.M)]
    found = []
    for m in re.finditer(rf"^{start}", text, re.I | re.M):
        stop = next((e for e in ends if e > m.end()), None)
        if stop is not None or not must_end:
            found.append(text[m.start() : stop])
    best = max(found, key=len, default="")
    return best.strip() if len(best) >= _SHORTEST else None


def risk_factors(text: str) -> str | None:
    return _between(text, *_RISKS)


def results_discussion(text: str, form: str) -> str | None:
    return _between(text, *_RESULTS[form]) or _between(text, *_UNNUMBERED, must_end=True)
