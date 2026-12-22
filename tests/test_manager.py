"""The portfolio math, checked against figures worked out by hand.

The sample portfolio adds up to $100,000, so a percentage is dollars divided by 1,000.
"""

from __future__ import annotations

from decimal import Decimal

import pytest

from engine.manager import Manager, TradeCheck
from engine.portfolio import Portfolio
from engine.sample import sample_portfolio

D = Decimal


def check(manager: Manager, side: str, ticker: str, amount: int, account: str) -> TradeCheck:
    assert side in ("buy", "sell")
    return manager.check_trade(side, ticker, D(amount), manager.accounts[account])  # type: ignore[arg-type]


def changed(**rules: object) -> Manager:
    data = sample_portfolio().model_dump()
    data["rules"] |= rules
    return Manager(Portfolio.model_validate(data))


def test_the_total(manager: Manager) -> None:
    assert manager.invested == 100_000


def test_exposure_counts_what_funds_hold(manager: Manager) -> None:
    kite = manager.exposure("KITE")
    assert kite.direct == 4000
    assert kite.via_funds == 1050 + 330  # 5% of $21,000 and 5% of $6,600


def test_splits_and_drift(manager: Manager) -> None:
    taxable = manager.split(manager.accounts["Taxable"])
    assert (taxable.us, taxable.intl) == (21000, 9000)
    assert taxable.drift == 10  # 70% against 60%
    assert manager.split(manager.accounts["Rollover IRA"]).drift is None


def test_review_finds_what_is_wrong(manager: Manager) -> None:
    review = manager.review()
    assert review.issues == [
        "Taxable has drifted: too much US.",
        "KITE is over the limit for one stock.",
        "GROWX in Rollover IRA costs more than your fee limit.",
    ]
    # 8.40 + 7.20 + 292.50 + 2.64 + 5.12
    assert review.fees_per_year == D("315.86")
    assert sum(review.by_type.values()) == manager.invested


def test_new_money_closes_the_gap(manager: Manager) -> None:
    # 60% of $31,000 is $18,600, and there's already $21,000 of US, so it all goes abroad.
    plan = manager.plan_new_money(manager.accounts["Taxable"], D(1000))
    assert [(b.ticker, b.amount) for b in plan.buys] == [("WORLDX", 1000)]
    # With $10,000: 60% of $40,000 is $24,000, so $3,000 US and $7,000 international.
    plan = manager.plan_new_money(manager.accounts["Taxable"], D(10000))
    assert [(b.ticker, b.amount) for b in plan.buys] == [("USMKT", 3000), ("WORLDX", 7000)]
    assert plan.us_pct_after == 60


def test_new_money_without_a_split_goes_to_the_us_fund(manager: Manager) -> None:
    plan = manager.plan_new_money(manager.accounts["Rollover IRA"], D(500))
    assert [(b.ticker, b.amount) for b in plan.buys] == [("GROWX", 500)]


@pytest.mark.parametrize("cents", range(1, 2000, 37))
def test_new_money_is_always_fully_used(manager: Manager, cents: int) -> None:
    amount = D(cents) / 100 + 400
    plan = manager.plan_new_money(manager.accounts["Old 403b"], amount)
    assert sum(b.amount for b in plan.buys) == amount
    assert all(b.amount >= 1 for b in plan.buys)


@pytest.mark.parametrize(
    ("side", "ticker", "amount", "account", "broken"),
    [
        ("buy", "FERN", 1200, "Taxable", None),  # exactly 3%
        ("buy", "FERN", 1201, "Taxable", "limit for one pick"),
        ("buy", "NEWCO", 2200, "Taxable", None),  # all picks at exactly 8%
        ("buy", "KITE", 1, "Taxable", "no-new-money"),
        ("buy", "USMKT", 2200, "Taxable", None),
        ("buy", "USMKT", 2201, "Taxable", "enough cash"),
        ("sell", "PLUM", 1, "Taxable", "never-sell"),
        ("sell", "FERN", 1801, "Taxable", "doesn't hold"),
        ("sell", "KITE", 1000, "Rollover IRA", "doesn't hold"),
        ("sell", "KITE", 1000, "Taxable", None),
    ],
)
def test_rules(
    manager: Manager, side: str, ticker: str, amount: int, account: str, broken: str | None
) -> None:
    result = check(manager, side, ticker, amount, account)
    assert result.allowed is (broken is None)
    if broken:
        assert broken in " ".join(result.broken)


def test_all_picks_together_have_a_limit() -> None:
    manager = changed(max_all_picks_pct=D("6.5"))
    assert check(manager, "buy", "NEWCO", 700, "Taxable").allowed
    assert "together" in check(manager, "buy", "NEWCO", 701, "Taxable").broken[0]


def test_zero_means_no_picks() -> None:
    manager = changed(max_all_picks_pct=D(0))
    assert not check(manager, "buy", "NEWCO", 1, "Taxable").allowed
    assert "Picks together are over their limit." in manager.review().issues


def test_picks_are_refused_unless_the_rules_allow_them() -> None:
    data = sample_portfolio().model_dump()
    del data["rules"]
    manager = Manager(Portfolio.model_validate(data))
    assert not check(manager, "buy", "NEWCO", 1, "Taxable").allowed


def test_tax_on_a_long_term_gain() -> None:
    result = check(changed(never_sell=[]), "sell", "PLUM", 1500, "Taxable")
    assert (result.gain, result.tax) == (1000, 150)  # two thirds is gain, taxed at 15%


def test_tax_on_a_short_term_gain(manager: Manager) -> None:
    result = check(manager, "sell", "FERN", 1800, "Taxable")
    assert (result.gain, result.tax) == (300, 66)  # taxed at 22%


def test_a_loss_warns_about_wash_sales(manager: Manager) -> None:
    result = check(manager, "sell", "KITE", 4000, "Taxable")
    assert (result.gain, result.tax) == (-1000, 0)
    assert "30 days" in " ".join(result.notes)


def test_no_tax_in_a_retirement_account(manager: Manager) -> None:
    result = check(manager, "sell", "USMKT", 1000, "Old 403b")
    assert result.allowed and result.tax is None


def test_an_unknown_cost_is_not_treated_as_zero() -> None:
    data = sample_portfolio().model_dump()
    next(h for h in data["holdings"] if h["ticker"] == "KITE")["basis"] = None
    result = check(Manager(Portfolio.model_validate(data)), "sell", "KITE", 1000, "Taxable")
    assert result.tax is None
    assert "unknown" in " ".join(result.notes)


@pytest.mark.parametrize(
    "change",
    [
        {"account": "Nowhere"},
        {"region": None},
        {"value": -1},
        {"valeu": 5},
        {"ticker": "KITE"},
    ],
)
def test_bad_portfolios_are_refused(change: dict[str, object]) -> None:
    data = sample_portfolio().model_dump()
    data["holdings"][0] |= change
    with pytest.raises(ValueError):
        Portfolio.model_validate(data)
