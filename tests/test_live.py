"""The live ranking, from fake SEC and price sources."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest
from test_sources import ASSETS, facts, flow

from engine.stocks import load_snapshot, save_snapshot
from research.invented import invented_snapshot, trading_days
from research.live import build, last_finished_day, look_up
from research.ranking import MONTH, YEAR
from sources.prices import PriceError
from sources.sec import Company, SecError

DAYS = [d for d in trading_days(date(2025, 10, 1), 2) if d <= date(2026, 12, 23)]
TODAY = DAYS[-1]


def company_facts(gross: float, shares: float = 100, public_float: float = 0) -> dict[str, Any]:
    found = facts(
        Assets=ASSETS,
        GrossProfit=flow(gross, 0, 0),
        NetCashProvidedByUsedInOperatingActivities=flow(200, 140, 170),
        PaymentsToAcquirePropertyPlantAndEquipment=flow(50, 30, 45),
        WeightedAverageNumberOfDilutedSharesOutstanding=[
            ("2026-07-01", "2026-09-30", shares, "2026-10-30", "B")
        ],
    )
    if public_float:
        rows = [{"end": "2026-06-30", "val": public_float}]
        found["dei"] = {"EntityPublicFloat": {"units": {"USD": rows}}}
    return found


class FakeSec:
    def __init__(self, known: dict[str, dict[str, Any] | None]) -> None:
        self._known = dict(enumerate(known.values(), 1))
        self._companies = [Company(i, t, f"{t} Inc") for i, t in enumerate(known, 1)]

    def companies(self) -> list[Company]:
        return self._companies

    def facts(self, cik: int) -> dict[str, Any]:
        found = self._known[cik]
        if found is None:
            raise SecError("not found")
        return found


class FakePrices:
    def __init__(self, year_ago: dict[str, float], days: list[date] = DAYS) -> None:
        self._days, self._year_ago = days, year_ago

    def trading_days(self, today: date) -> list[date]:
        return self._days

    def closes(self, day: date) -> dict[str, float]:
        if day == self._days[-1 - YEAR]:
            return self._year_ago
        # A jump in the last month must not count: momentum skips it.
        return dict.fromkeys(("GOOD", "WEAK", "BANK", "LOST"), 10 if day != TODAY else 50)

    def splits(self, since: date, until: date) -> dict[str, Any]:
        return {}


def test_a_live_ranking() -> None:
    sec = FakeSec(
        {
            "GOOD": company_facts(500),
            "WEAK": company_facts(100),
            "BANK": facts(
                Assets=ASSETS,
                WeightedAverageNumberOfDilutedSharesOutstanding=[
                    ("2026-07-01", "2026-09-30", 100, "2026-10-30", "B")
                ],
            ),
            "LOST": None,
            "UNPRICED": company_facts(900),
        }
    )
    prices = FakePrices({"GOOD": 5, "WEAK": 10, "BANK": 10})
    snapshot = build(sec, prices, TODAY)  # type: ignore[arg-type]
    assert [r.ticker for r in snapshot.rows] == ["GOOD", "WEAK"]
    top = snapshot.rows[0]
    assert top.momentum.percent == 100.0
    assert top.market_cap == 5000
    assert top.value.percent == 3.3  # 165 / 5,000
    assert snapshot.considered == 3
    assert sum(snapshot.left_out.values()) == 2
    save_snapshot(snapshot)
    assert load_snapshot() == snapshot


def test_no_ranking_without_a_year_of_prices() -> None:
    with pytest.raises(PriceError):
        build(FakeSec({}), FakePrices({}, DAYS[-MONTH:]), TODAY)  # type: ignore[arg-type]


FERN = Company(1, "FERN", "Fernwood")


def test_a_split_since_the_filing_adjusts_the_share_count() -> None:
    splits = {"FERN": [(date(2026, 11, 20), 4.0), (date(2026, 9, 1), 10.0)]}
    found = look_up(FERN, company_facts(500), 10, splits, TODAY)
    assert not isinstance(found, str) and found.market_cap == 100 * 4 * 10


def test_a_share_count_in_the_wrong_units_is_caught() -> None:
    wrong = company_facts(500, shares=0.1, public_float=1000)
    assert look_up(FERN, wrong, 10, {}, TODAY) == "share count doesn't fit the company's size"


def test_an_old_filing_is_left_out() -> None:
    later = TODAY + timedelta(days=200)
    assert look_up(FERN, company_facts(500), 10, {}, later) == "no recent filing"


def test_a_filing_made_today_waits_until_tomorrow() -> None:
    found = look_up(FERN, company_facts(500), 10, {}, date(2026, 10, 30))
    assert not isinstance(found, str) and found.filing is not None
    assert found.filing.filed == date(2026, 2, 10)


def test_a_day_counts_only_once_its_prices_are_final() -> None:
    assert last_finished_day(datetime(2026, 12, 23, 22, 0, tzinfo=UTC)) == date(2026, 12, 22)
    assert last_finished_day(datetime(2026, 12, 23, 23, 30, tzinfo=UTC)) == date(2026, 12, 23)


def test_the_demo_ranking_is_labeled_invented() -> None:
    demo = invented_snapshot(TODAY)
    assert demo.source == "invented" and "invented" in demo.notice
    assert [r.rank for r in demo.rows] == list(range(1, len(demo.rows) + 1))
    assert all(r.cik == 0 and r.filed <= TODAY for r in demo.rows)
