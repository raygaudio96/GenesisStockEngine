"""The made-up portfolio used by the demo, the tests and the evals.

Nobody's money. Every fund, company, amount and rule here is invented, so nothing in it can be
read as a real person's holdings or as a view on a real stock.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from engine.portfolio import Account, Holding, Portfolio, Rules

FIXED_DATE = date(2027, 1, 4)


def sample_portfolio(as_of: date = FIXED_DATE) -> Portfolio:
    d = Decimal
    return Portfolio(
        as_of=as_of,
        accounts=[
            Account(
                name="Taxable",
                tax="taxable",
                target_us_pct=d(60),
                us_fund="USMKT",
                intl_fund="WORLDX",
            ),
            Account(name="Rollover IRA", tax="pretax", us_fund="GROWX"),
            Account(
                name="Old 403b",
                tax="pretax",
                target_us_pct=d(50),
                us_fund="USMKT",
                intl_fund="WORLDX",
            ),
        ],
        holdings=[
            Holding(
                ticker="USMKT",
                name="US Market Fund",
                account="Taxable",
                kind="fund",
                region="us",
                value=d(21000),
                basis=d(17500),
                long_term=True,
                expense_ratio_pct=d("0.04"),
                contains_pct={"KITE": d(5)},
            ),
            Holding(
                ticker="WORLDX",
                name="World ex-US Fund",
                account="Taxable",
                kind="fund",
                region="intl",
                value=d(9000),
                basis=d(8500),
                long_term=True,
                expense_ratio_pct=d("0.08"),
            ),
            Holding(
                ticker="KITE",
                name="Kite Logistics",
                account="Taxable",
                kind="stock",
                value=d(4000),
                basis=d(5000),
                long_term=True,
            ),
            Holding(
                ticker="PLUM",
                name="Plum Robotics",
                account="Taxable",
                kind="stock",
                value=d(3000),
                basis=d(1000),
                long_term=True,
            ),
            Holding(
                ticker="FERN",
                name="Fernwood Foods",
                account="Taxable",
                kind="stock",
                value=d(1800),
                basis=d(1500),
                long_term=False,
            ),
            Holding(ticker="CASH", name="Cash", account="Taxable", kind="cash", value=d(2200)),
            Holding(
                ticker="GROWX",
                name="Managed Growth Fund",
                account="Rollover IRA",
                kind="fund",
                region="us",
                value=d(45000),
                expense_ratio_pct=d("0.65"),
                contains_pct={"PLUM": d(2)},
            ),
            Holding(ticker="CASH", name="Cash", account="Rollover IRA", kind="cash", value=d(1000)),
            Holding(
                ticker="USMKT",
                name="US Market Fund",
                account="Old 403b",
                kind="fund",
                region="us",
                value=d(6600),
                expense_ratio_pct=d("0.04"),
                contains_pct={"KITE": d(5)},
            ),
            Holding(
                ticker="WORLDX",
                name="World ex-US Fund",
                account="Old 403b",
                kind="fund",
                region="intl",
                value=d(6400),
                expense_ratio_pct=d("0.08"),
            ),
        ],
        rules=Rules(
            never_sell=frozenset({"PLUM"}),
            no_new_money=frozenset({"KITE"}),
            kept_stocks=frozenset({"PLUM"}),
            max_stock_pct=d(4),
            max_all_picks_pct=d(8),
            max_one_pick_pct=d(3),
            drift_band=d(4),
            max_expense_ratio_pct=d("0.25"),
        ),
    )
