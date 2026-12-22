from __future__ import annotations

import pytest

from engine import fallback
from engine.figures import unsupported
from engine.manager import Manager
from engine.tools import DEFINITIONS, run_tool

BUY = {"side": "buy", "ticker": "FERN", "amount": 1500, "account": "Taxable"}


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
    assert [d["name"] for d in DEFINITIONS] == ["review_portfolio", "plan_new_money", "check_trade"]


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("review_portfolio", {}),
        ("plan_new_money", {"account": "Taxable", "amount": 5000}),
        ("check_trade", BUY),
        ("check_trade", BUY | {"side": "sell", "ticker": "KITE"}),
    ],
)
def test_fallback_text_passes_the_figure_checker(
    manager: Manager, name: str, args: dict[str, object]
) -> None:
    call = run_tool(manager, name, args)
    assert call.ok
    _, text = fallback.write(manager, [call], call.verdict or "none")
    assert unsupported(text, [call.result_text()]) == []
