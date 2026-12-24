from __future__ import annotations

from dataclasses import replace
from datetime import date

import pytest
from test_paper import note

from engine import fallback
from engine.figures import unsupported
from engine.manager import Manager
from engine.tools import DEFINITIONS, Stocks, run_tool
from research.invented import invented_snapshot

BUY = {"side": "buy", "ticker": "FERN", "amount": 1500, "account": "Taxable"}
STOCKS = Stocks(invented_snapshot(date(2027, 1, 4)))


def test_review(manager: Manager) -> None:
    result = run_tool(manager, "review_portfolio", {}).result
    taxable = next(a for a in result["accounts"] if a["name"] == "Taxable")
    assert (taxable["us_now"], taxable["international_now"]) == ("70%", "30%")
    assert taxable["status"] == "drifted"
    assert result["fund_fees_per_year"] == "$315.86"


def test_a_blocked_trade_names_the_rule(manager: Manager) -> None:
    call = run_tool(manager, "check_trade", BUY)
    assert call.verdict == "blocked"
    assert call.result["share_of_portfolio_after"] == "3.3%"
    assert call.result["limit_for_one_pick"] == "3%"


def test_tickers_and_accounts_ignore_case(manager: Manager) -> None:
    call = run_tool(manager, "check_trade", BUY | {"ticker": "fern", "account": " taxable"})
    assert call.ok


@pytest.mark.parametrize(
    "change",
    [{"account": "Savings"}, {"amount": 0}, {"side": "short"}, {"ticker": "$$"}, {"extra": 1}],
)
def test_bad_calls_come_back_as_errors(manager: Manager, change: dict[str, object]) -> None:
    call = run_tool(manager, "check_trade", BUY | change)
    assert not call.ok and call.verdict is None and call.result["error"]


def test_unknown_tool(manager: Manager) -> None:
    assert not run_tool(manager, "place_trade", {}).ok


def test_no_tool_can_trade() -> None:
    assert [d["name"] for d in DEFINITIONS] == [
        "review_portfolio",
        "plan_new_money",
        "check_trade",
        "rank_stocks",
        "look_up_stock",
    ]


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("review_portfolio", {}),
        ("plan_new_money", {"account": "Taxable", "amount": 5000}),
        ("check_trade", BUY),
        ("check_trade", BUY | {"side": "sell", "ticker": "KITE"}),
        ("rank_stocks", {"count": 5}),
        ("look_up_stock", {"ticker": "S053"}),
    ],
)
def test_fallback_text_passes_the_figure_checker(
    manager: Manager, name: str, args: dict[str, object]
) -> None:
    call = run_tool(manager, name, args, STOCKS)
    assert call.ok
    _, text = fallback.write(manager, [call], call.verdict or "none")
    assert unsupported(text, [call.result_text()]) == []


def test_a_ranked_stock_comes_with_the_owners_rules_and_a_caution(manager: Manager) -> None:
    result = run_tool(manager, "rank_stocks", {"count": 3}, STOCKS).result
    assert [s["rank"] for s in result["top"]] == [1, 2, 3]
    assert "3%" in result["rules_on_picks"] and "8%" in result["rules_on_picks"]
    assert "invented" in result["what_it_means"]


def test_a_note_is_passed_on_with_both_sides(manager: Manager) -> None:
    ticker = STOCKS.snapshot.rows[0].ticker if STOCKS.snapshot else ""
    without = run_tool(manager, "look_up_stock", {"ticker": ticker}, STOCKS).result
    assert without["research_note"] == "none written yet"
    flagged = replace(STOCKS, note_for=lambda t: note(t, "legal"))
    found = run_tool(manager, "look_up_stock", {"ticker": ticker}, flagged).result
    assert set(found["research_note"]) >= {"case_for", "case_against", "flag"}


@pytest.mark.parametrize("stocks", [None, STOCKS])
def test_an_unranked_stock_is_an_error_the_model_can_read(
    manager: Manager, stocks: Stocks | None
) -> None:
    call = run_tool(manager, "look_up_stock", {"ticker": "KITE"}, stocks)
    assert not call.ok and "rank" in call.result["error"]
