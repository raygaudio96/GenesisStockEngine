"""Does the backtest tell the truth? Each test is a way that backtests usually lie."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from research import backtest
from research.backtest import Settings, run, share_of_random_beaten, summarize
from research.invented import invented_market, trading_days
from research.ledger import Ledger, SpentError
from research.market import Filing, Market, Stock, View
from research.ranking import Measures, Ranked, percentiles, rank

START, END = date(2001, 3, 1), date(2009, 12, 1)
DAYS = trading_days(date(2020, 1, 1), 1)
NOTHING = Measures(0, 0, 0)


def flat(ticker: str, prices: list[float], filings: list[Filing] | None = None) -> Stock:
    return Stock(ticker, DAYS[: len(prices)], prices, prices, filings or [], [(DAYS[0], None)])


def always(*tickers: str) -> backtest.Ranking:
    def ranking(view: View) -> list[Ranked]:
        return [Ranked(t, 1, NOTHING) for t in tickers if t in view.members()]

    return ranking


# -- it can't see the future ---------------------------------------------------------------


def test_nothing_after_the_day_changes_the_ranking() -> None:
    market = invented_market(edge=0.1, stocks=40, years=4)
    day = market.days[700]
    before = rank(market.as_of(day))
    assert before

    def rewrite(s: Stock) -> Stock:
        prices = [p if d <= day else p * 50 for d, p in zip(s.days, s.total_return, strict=True)]
        filings = [f if f.filed < day else Filing(f.filed, 1, 1, 1) for f in s.filings]
        return replace(s, total_return=prices, market_cap=prices, filings=filings)

    # Market cap is price times a fixed share count here, so rebuild both sides the same way.
    same_caps = Market(
        market.days,
        market.index,
        [replace(s, market_cap=s.total_return) for s in market.stocks.values()],
    )
    changed = Market(market.days, market.index, [rewrite(s) for s in market.stocks.values()])
    assert rank(changed.as_of(day)) == rank(same_caps.as_of(day))


def test_a_filing_counts_from_the_day_after_it_is_filed() -> None:
    old, new = Filing(DAYS[5], 1, 1, 1), Filing(DAYS[50], 2, 1, 1)
    market = Market(DAYS, [1.0] * len(DAYS), [flat("A", [1.0] * len(DAYS), [old, new])])
    assert market.as_of(DAYS[5]).filing("A") is None
    assert market.as_of(DAYS[50]).filing("A") == old
    assert market.as_of(DAYS[51]).filing("A") == new


def test_index_members_are_the_ones_from_that_day() -> None:
    prices = [1.0] * len(DAYS)
    left = replace(flat("LEFT", prices), spells=[(DAYS[0], DAYS[100])])
    joined = replace(flat("JOINED", prices), spells=[(DAYS[100], None)])
    market = Market(DAYS, prices, [left, joined])
    assert market.as_of(DAYS[99]).members() == ["LEFT"]
    assert market.as_of(DAYS[100]).members() == ["JOINED"]


def test_trades_happen_the_day_after_the_signal() -> None:
    # The price doubles on the first trading day of February, after January's signal.
    february = next(i for i, d in enumerate(DAYS) if d.month == 2)
    prices = [1.0] * february + [2.0] * (len(DAYS) - february)
    market = Market(DAYS, [1.0] * len(DAYS), [flat("A", prices)])
    result = run(market, DAYS[0], DAYS[-1], Settings(1, 1, cost=0), always("A"))
    assert result.days[0] == DAYS[february]
    assert result.portfolio[-1] == pytest.approx(1)


# -- failures, costs and arithmetic --------------------------------------------------------


def test_a_company_that_fails_costs_money() -> None:
    falling = [1.0] * 60 + [0.1] * 20  # then it stops trading
    market = Market(DAYS, [1.0] * len(DAYS), [flat("BAD", falling), flat("OK", [1.0] * len(DAYS))])
    settings = Settings(2, 2, cost=0)
    result = run(market, DAYS[0], DAYS[-1], settings, always("BAD", "OK"))
    assert result.portfolio[-1] == pytest.approx(0.55)
    harsh = replace(settings, delisting_loss=1)
    harsher = run(market, DAYS[0], DAYS[-1], harsh, always("BAD", "OK"))
    assert harsher.portfolio[-1] == pytest.approx(0.5)


def test_costs_are_paid_on_both_sides() -> None:
    market = Market(DAYS, [1.0] * len(DAYS), [flat(t, [1.0] * len(DAYS)) for t in "AB"])

    def switch(view: View) -> list[Ranked]:
        return [Ranked("A" if view.day.month == 1 else "B", 1, NOTHING)]

    result = run(market, DAYS[0], DAYS[-1], Settings(1, 1, cost=0.01), switch)
    assert result.portfolio[-1] == pytest.approx(0.99**3)  # buy A, sell A, buy B


def test_a_kept_stock_is_not_traded() -> None:
    market = Market(DAYS, [1.0] * len(DAYS), [flat(t, [1.0] * len(DAYS)) for t in "AB"])

    def swap_places(view: View) -> list[Ranked]:
        order = "AB" if view.day.month % 2 else "BA"
        return [Ranked(t, 1, NOTHING) for t in order]

    assert run(market, DAYS[0], DAYS[-1], Settings(1, 2), swap_places).turnover == 0
    assert run(market, DAYS[0], DAYS[-1], Settings(1, 1), swap_places).turnover > 5


def test_percentiles_share_ties() -> None:
    assert percentiles({"a": 1, "b": 2, "c": 2, "d": 3}) == {"a": 0, "b": 0.5, "c": 0.5, "d": 1}


def test_worst_fall() -> None:
    assert backtest.worst_fall([1, 2, 1, 3, 2.4]) == -0.5


# -- it finds an edge when there is one, and only then -------------------------------------


def test_a_real_edge_is_found() -> None:
    market = invented_market(edge=0.10)
    result = run(market, START, END)
    summary = summarize(result)
    assert summary.portfolio_per_year > summary.index_per_year + 0.03
    assert summary.t_stat > 2
    assert share_of_random_beaten(market, result, START, END, Settings(), draws=20) >= 0.95


def test_no_edge_is_reported_as_none() -> None:
    gaps = []
    for seed in range(8):
        summary = summarize(run(invented_market(edge=0, seed=seed), START, END))
        gaps.append(summary.portfolio_per_year - summary.index_per_year)
    assert abs(sum(gaps) / len(gaps)) < 0.02


# -- the record ----------------------------------------------------------------------------


def test_the_test_years_can_only_be_used_once(tmp_path: Path) -> None:
    ledger, settings = Ledger(tmp_path / "ledger.jsonl"), Settings()
    small = invented_market(stocks=30, years=4)
    summary = summarize(run(small, date(2001, 3, 1), date(2003, 12, 1)))
    with pytest.raises(SpentError, match="tuning years first"):
        ledger.add("test", settings, summary, 0.5, "skipped tuning")
    ledger.add("tuning", settings, summary, 0.5, "first try")
    with pytest.raises(SpentError, match="tuning years first"):
        ledger.add("test", replace(settings, buy_top=10), summary, 0.5, "a different version")
    ledger.add("test", settings, summary, 0.5, "the one final run")
    with pytest.raises(SpentError, match="already been used"):
        ledger.add("test", settings, summary, 0.5, "again")
    assert [r["note"] for r in ledger.rows()] == ["first try", "the one final run"]
