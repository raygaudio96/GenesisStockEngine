"""The portfolio a caller sends with each question. It is never stored.

There is no field for account numbers or institutions, and the model never sees this whole:
only tool results reach it.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Money = Annotated[Decimal, Field(ge=0, le=100_000_000, decimal_places=2)]
Percent = Annotated[Decimal, Field(ge=0, le=100, decimal_places=4)]
Label = Annotated[str, Field(min_length=1, max_length=60)]
Ticker = Annotated[str, Field(pattern=r"^[A-Z][A-Z0-9.\-]{0,9}$")]

Region = Literal["us", "intl"]
Kind = Literal["fund", "stock", "crypto", "cash"]
Tax = Literal["taxable", "roth", "pretax", "hsa"]


class _Strict(BaseModel):
    """Unknown fields are an error, so a caller's typo can't silently drop a rule."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Holding(_Strict):
    ticker: Ticker
    name: Label
    account: Label
    kind: Kind
    #: Stock funds only. Leave out for anything else.
    region: Region | None = None
    value: Money
    #: What was paid. None when unknown, which is different from zero.
    basis: Money | None = None
    #: Held over a year. None when unknown.
    long_term: bool | None = None
    expense_ratio_pct: Percent = Decimal(0)
    #: For funds: the share of the fund in single stocks also held directly.
    contains_pct: dict[Ticker, Percent] = Field(default_factory=dict, max_length=20)


class Account(_Strict):
    name: Label
    tax: Tax
    #: Share of this account's stock funds that should be US; the rest is international.
    #: None means the account has no split and new money all goes to us_fund.
    target_us_pct: Percent | None = None
    us_fund: Ticker
    intl_fund: Ticker | None = None

    @model_validator(mode="after")
    def _split_needs_both_funds(self) -> Self:
        if self.target_us_pct is not None and self.target_us_pct < 100 and not self.intl_fund:
            raise ValueError("an account with an international share needs an intl_fund")
        return self


class Rules(_Strict):
    """The owner's rules. Code enforces them; the model can't waive one."""

    never_sell: frozenset[Ticker] = frozenset()
    no_new_money: frozenset[Ticker] = frozenset()
    #: Held by choice from before. They don't count toward the limit on picks.
    kept_stocks: frozenset[Ticker] = frozenset()
    #: Any one stock, counting what the funds hold of it.
    max_stock_pct: Percent = Decimal(10)
    #: All picks together. Zero means no picks with real money.
    max_all_picks_pct: Percent = Decimal(0)
    max_one_pick_pct: Percent = Decimal(2)
    #: How far an account may drift from its split before it needs attention, in points.
    drift_band: Percent = Decimal(5)
    max_expense_ratio_pct: Percent = Decimal("0.50")


class TaxRates(_Strict):
    long_term_pct: Percent = Decimal(15)
    short_term_pct: Percent = Decimal(22)


class Portfolio(_Strict):
    as_of: date
    accounts: list[Account] = Field(min_length=1, max_length=20)
    holdings: list[Holding] = Field(min_length=1, max_length=200)
    rules: Rules = Rules()
    tax_rates: TaxRates = TaxRates()

    @model_validator(mode="after")
    def _check(self) -> Self:
        names = [a.name for a in self.accounts]
        if len(names) != len(set(names)):
            raise ValueError("account names must be unique")
        rows = [(h.account, h.ticker) for h in self.holdings]
        if len(rows) != len(set(rows)):
            raise ValueError("list each ticker once per account")
        kinds: dict[str, Kind] = {}
        for h in self.holdings:
            if h.account not in names:
                raise ValueError("a holding names an account that isn't listed")
            if (h.kind == "fund") != (h.region is not None):
                raise ValueError("funds need a region, and only funds have one")
            if kinds.setdefault(h.ticker, h.kind) != h.kind:
                raise ValueError("a ticker can't be two kinds of holding")
        if sum(h.value for h in self.holdings) <= 0:
            raise ValueError("the portfolio is empty")
        return self
