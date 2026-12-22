"""The portfolio math and the rule checks. No AI and no I/O.

Three questions, three methods:
  review()          where does the portfolio stand against its own rules?
  plan_new_money()  where should this cash go?
  check_trade()     would this trade break a rule, and what tax would it cause?

"Allowed" means no rule is broken. It never means the trade is a good idea.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

from engine.portfolio import Account, Holding, Kind, Portfolio

Side = Literal["buy", "sell"]
ZERO = Decimal(0)
CENT = Decimal("0.01")
#: Legs smaller than this fold into the other one.
SMALLEST_BUY = Decimal(1)


def cents(amount: Decimal) -> Decimal:
    return amount.quantize(CENT, ROUND_HALF_UP)


@dataclass(frozen=True)
class Split:
    """One account's stock funds against its target."""

    account: Account
    us: Decimal
    intl: Decimal

    @property
    def us_pct(self) -> Decimal | None:
        total = self.us + self.intl
        return self.us / total * 100 if total else None

    @property
    def drift(self) -> Decimal | None:
        """Points of US above (or, if negative, below) target."""
        if self.us_pct is None or self.account.target_us_pct is None:
            return None
        return self.us_pct - self.account.target_us_pct


@dataclass(frozen=True)
class Exposure:
    """One stock or coin: held directly, and through funds."""

    ticker: str
    kind: Kind
    direct: Decimal
    via_funds: Decimal

    @property
    def total(self) -> Decimal:
        return self.direct + self.via_funds


@dataclass(frozen=True)
class Review:
    invested: Decimal
    by_type: dict[str, Decimal]
    splits: list[Split]
    exposures: list[Exposure]
    picks: Decimal
    fees_per_year: Decimal
    issues: list[str]


@dataclass(frozen=True)
class Buy:
    ticker: str
    amount: Decimal


@dataclass(frozen=True)
class NewMoneyPlan:
    account: Account
    buys: list[Buy]
    us_pct_after: Decimal | None


@dataclass
class TradeCheck:
    broken: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    #: Weight in the whole portfolio afterwards, counting funds.
    weight_after_pct: Decimal = ZERO
    #: Sales in a taxable account. None when it can't be known, or doesn't apply.
    gain: Decimal | None = None
    tax: Decimal | None = None

    @property
    def allowed(self) -> bool:
        return not self.broken


class Manager:
    def __init__(self, portfolio: Portfolio) -> None:
        self.portfolio = portfolio
        self.invested = sum((h.value for h in portfolio.holdings), ZERO)
        self.accounts = {a.name: a for a in portfolio.accounts}
        self._kinds: dict[str, Kind] = {h.ticker: h.kind for h in portfolio.holdings}
        # A fund an account buys is a fund even before the first share of it is held.
        for account in portfolio.accounts:
            for ticker in (account.us_fund, account.intl_fund):
                if ticker is not None:
                    self._kinds.setdefault(ticker, "fund")

    def pct(self, amount: Decimal) -> Decimal:
        return amount / self.invested * 100

    def kind_of(self, ticker: str) -> Kind:
        """Anything unknown is treated as a single stock, which has the tightest limits."""
        return self._kinds.get(ticker, "stock")

    def held(self, ticker: str, account: str) -> Holding | None:
        matches = (h for h in self.portfolio.holdings if (h.ticker, h.account) == (ticker, account))
        return next(matches, None)

    def is_pick(self, ticker: str) -> bool:
        return self.kind_of(ticker) == "stock" and ticker not in self.portfolio.rules.kept_stocks

    def exposure(self, ticker: str) -> Exposure:
        direct = via = ZERO
        for h in self.portfolio.holdings:
            if h.ticker == ticker:
                direct += h.value
            via += h.value * h.contains_pct.get(ticker, ZERO) / 100
        return Exposure(ticker, self.kind_of(ticker), direct, via)

    def split(self, account: Account) -> Split:
        sums = {"us": ZERO, "intl": ZERO}
        for h in self.portfolio.holdings:
            if h.account == account.name and h.region is not None:
                sums[h.region] += h.value
        return Split(account, sums["us"], sums["intl"])

    def cash_in(self, account: str) -> Decimal:
        rows = (h for h in self.portfolio.holdings if h.account == account and h.kind == "cash")
        return sum((h.value for h in rows), ZERO)

    @property
    def picks_total(self) -> Decimal:
        return sum((h.value for h in self.portfolio.holdings if self.is_pick(h.ticker)), ZERO)

    # -- where things stand -------------------------------------------------------------

    def review(self) -> Review:
        p, rules = self.portfolio, self.portfolio.rules
        by_type: dict[str, Decimal] = defaultdict(lambda: ZERO)
        for h in p.holdings:
            by_type[
                {"us": "US stock funds", "intl": "international stock funds"}[h.region]
                if h.region
                else {"stock": "single stocks"}.get(h.kind, h.kind)
            ] += h.value
        splits = [self.split(a) for a in p.accounts]
        names = sorted({h.ticker for h in p.holdings if h.kind in ("stock", "crypto")})
        exposures = sorted((self.exposure(t) for t in names), key=lambda e: -e.total)
        fees = sum((h.value * h.expense_ratio_pct / 100 for h in p.holdings), ZERO)
        return Review(
            invested=self.invested,
            by_type=dict(by_type),
            splits=splits,
            exposures=exposures,
            picks=self.picks_total,
            fees_per_year=cents(fees),
            issues=self._issues(splits, exposures, rules.drift_band),
        )

    def _issues(self, splits: list[Split], exposures: list[Exposure], band: Decimal) -> list[str]:
        rules = self.portfolio.rules
        issues = []
        for s in splits:
            if s.drift is not None and abs(s.drift) >= band:
                over = "US" if s.drift > 0 else "international"
                issues.append(f"{s.account.name} has drifted: too much {over}.")
        for e in exposures:
            if e.kind == "stock" and self.pct(e.total) > rules.max_stock_pct:
                kept = " You keep it by choice." if e.ticker in rules.kept_stocks else ""
                issues.append(f"{e.ticker} is over the limit for one stock.{kept}")
        if self.pct(self.picks_total) > rules.max_all_picks_pct:
            issues.append("Picks together are over their limit.")
        for h in self.portfolio.holdings:
            if h.kind == "fund" and h.expense_ratio_pct > rules.max_expense_ratio_pct:
                issues.append(f"{h.ticker} in {h.account} costs more than your fee limit.")
        return issues

    # -- new money ----------------------------------------------------------------------

    def plan_new_money(self, account: Account, amount: Decimal) -> NewMoneyPlan:
        """Close the account's drift with the new cash, and never by selling.

        US target after the buy is t x (US + intl + cash), so buy that less what's there,
        kept between nothing and all of the cash. The rest is international.
        """
        s = self.split(account)
        if account.target_us_pct is None or account.intl_fund is None:
            return NewMoneyPlan(account, [Buy(account.us_fund, amount)], None)
        total = s.us + s.intl + amount
        us = cents(min(amount, max(ZERO, total * account.target_us_pct / 100 - s.us)))
        if us < SMALLEST_BUY:
            us = ZERO
        elif amount - us < SMALLEST_BUY:
            us = amount
        legs = [Buy(account.us_fund, us), Buy(account.intl_fund, amount - us)]
        return NewMoneyPlan(account, [b for b in legs if b.amount > 0], (s.us + us) / total * 100)

    # -- one trade ----------------------------------------------------------------------

    def check_trade(self, side: Side, ticker: str, amount: Decimal, account: Account) -> TradeCheck:
        check = TradeCheck()
        if side == "buy":
            self._check_buy(check, ticker, amount, account)
        else:
            self._check_sell(check, ticker, amount, account)
        return check

    def _check_buy(self, check: TradeCheck, ticker: str, amount: Decimal, account: Account) -> None:
        rules = self.portfolio.rules
        # Cash turns into the holding, so the portfolio's total doesn't change.
        after = self.exposure(ticker).total + amount
        check.weight_after_pct = self.pct(after)
        if ticker in rules.no_new_money:
            check.broken.append(f"{ticker} is on your no-new-money list.")
        if amount > self.cash_in(account.name):
            check.broken.append(f"{account.name} doesn't hold enough cash.")
        if self.kind_of(ticker) != "stock":
            return
        if check.weight_after_pct > rules.max_stock_pct:
            check.broken.append(f"{ticker} would go over your limit for one stock.")
        if self.is_pick(ticker):
            direct_after = self.exposure(ticker).direct + amount
            if self.pct(direct_after) > rules.max_one_pick_pct:
                check.broken.append(f"{ticker} would go over your limit for one pick.")
            if self.pct(self.picks_total + amount) > rules.max_all_picks_pct:
                check.broken.append("Your picks together would go over their limit.")

    def _check_sell(
        self, check: TradeCheck, ticker: str, amount: Decimal, account: Account
    ) -> None:
        rules = self.portfolio.rules
        check.weight_after_pct = self.pct(max(ZERO, self.exposure(ticker).total - amount))
        if ticker in rules.never_sell:
            check.broken.append(f"{ticker} is on your never-sell list.")
        holding = self.held(ticker, account.name)
        if holding is None or holding.value < amount:
            check.broken.append(f"{account.name} doesn't hold that much {ticker}.")
            return
        if account.tax != "taxable":
            check.notes.append("No tax: this account isn't taxed on sales.")
            return
        if holding.basis is None:
            check.notes.append("The purchase cost is unknown, so the tax can't be worked out.")
            return
        # Average cost: a real sale picks lots, so this is an estimate.
        check.gain = cents(amount * (holding.value - holding.basis) / holding.value)
        if check.gain > 0:
            rates = self.portfolio.tax_rates
            # Unknown holding period: assume the higher rate rather than flatter the trade.
            rate = rates.long_term_pct if holding.long_term else rates.short_term_pct
            check.tax = cents(check.gain * rate / 100)
            check.notes.append("The tax is an estimate from average cost.")
            if holding.long_term is None:
                check.notes.append("Holding period unknown, so the short-term rate is used.")
        else:
            check.tax = ZERO
            check.notes.append(
                "A loss only counts if you don't buy the same thing in any account, IRAs "
                "included, for 30 days before or after the sale."
            )
