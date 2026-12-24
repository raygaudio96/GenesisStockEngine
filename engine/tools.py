"""The read-only tools the model may call.

Tools return figures already written out ("$2,500", "12.5%"). The model copies them instead of
formatting or adding, and the figure checker compares like with like.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Annotated, Any, Literal

from anthropic.types import ToolParam
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from engine.manager import Manager, Side, Split
from engine.notes import Note
from engine.portfolio import Account
from engine.stocks import Measure, Snapshot, StockRow
from engine.wording import day, money, percent

Verdict = Literal["allowed", "blocked"]
Result = dict[str, Any]
Amount = Annotated[Decimal, Field(gt=0, le=10_000_000, decimal_places=2)]


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReviewInput(_Input):
    pass


class NewMoneyInput(_Input):
    account: str
    amount: Amount


class TradeInput(_Input):
    side: Side
    ticker: Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9.\-]{0,9}$")]
    amount: Amount
    account: str


class RankInput(_Input):
    count: Annotated[int, Field(ge=1, le=10)]


class LookUpInput(_Input):
    ticker: Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9.\-]{0,9}$")]


def _no_note(_: str) -> Note | None:
    return None


@dataclass(frozen=True)
class Stocks:
    """The ranking and notes a question may draw on. Empty unless the caller supplies them."""

    snapshot: Snapshot | None = None
    note_for: Callable[[str], Note | None] = field(default=_no_note)


class ToolError(Exception):
    """A mistake in the call that the model can read and fix."""


def _account(manager: Manager, name: str) -> Account:
    for known, account in manager.accounts.items():
        if known.lower() == name.strip().lower():
            return account
    raise ToolError(f"No account has that name. Accounts: {', '.join(manager.accounts)}.")


def _split(manager: Manager, split: Split) -> Result:
    row: Result = {
        "name": split.account.name,
        "cash": money(manager.cash_in(split.account.name)),
    }
    target, us_pct, drift = split.account.target_us_pct, split.us_pct, split.drift
    if target is None or us_pct is None or drift is None:
        return row | {"target": "no US and international split"}
    # The two shares are rounded together so they always add up to 100.
    shown = Decimal(percent(us_pct).rstrip("%"))
    return row | {
        "us_now": percent(shown),
        "international_now": percent(100 - shown),
        "us_target": percent(target),
        "international_target": percent(100 - target),
        "status": "drifted"
        if abs(drift) >= manager.portfolio.rules.drift_band
        else "within its band",
    }


def review_portfolio(manager: Manager, _: ReviewInput) -> Result:
    review, rules = manager.review(), manager.portfolio.rules
    return {
        "as_of": day(manager.portfolio.as_of),
        "invested": money(review.invested),
        "mix": [
            {"type": k, "value": money(v), "share": percent(manager.pct(v))}
            for k, v in sorted(review.by_type.items(), key=lambda item: -item[1])
        ],
        "accounts": [_split(manager, s) for s in review.splits],
        "single_stocks_and_coins": [
            {
                "ticker": e.ticker,
                "held_directly": money(e.direct),
                "share_counting_funds": percent(manager.pct(e.total)),
            }
            for e in review.exposures
        ],
        "limit_for_one_stock": percent(rules.max_stock_pct),
        "picks_share": percent(manager.pct(review.picks)),
        "limit_for_all_picks": percent(rules.max_all_picks_pct),
        "never_sell": sorted(rules.never_sell),
        "no_new_money": sorted(rules.no_new_money),
        "fund_fees_per_year": money(review.fees_per_year),
        "issues": review.issues or ["None. Everything is inside your rules."],
    }


def plan_new_money(manager: Manager, args: NewMoneyInput) -> Result:
    account = _account(manager, args.account)
    plan = manager.plan_new_money(account, args.amount)
    result: Result = {
        "account": account.name,
        "amount": money(args.amount),
        "buys": [{"ticker": b.ticker, "amount": money(b.amount)} for b in plan.buys],
        "sells": "none",
    }
    if plan.us_pct_after is not None and account.target_us_pct is not None:
        result["us_share_after"] = percent(plan.us_pct_after)
        result["us_target"] = percent(account.target_us_pct)
    return result


def check_trade(manager: Manager, args: TradeInput) -> Result:
    account, ticker = _account(manager, args.account), args.ticker.upper()
    check = manager.check_trade(args.side, ticker, args.amount, account)
    result: Result = {
        "verdict": "allowed" if check.allowed else "blocked",
        "trade": f"{args.side} {money(args.amount)} of {ticker} in {account.name}",
        "rules_broken": check.broken,
        "notes": check.notes,
        "share_of_portfolio_after": percent(check.weight_after_pct),
    }
    if args.side == "buy":
        result["cash_in_account"] = money(manager.cash_in(account.name))
    if check.gain is not None and check.tax is not None:
        result["estimated_gain" if check.gain >= 0 else "estimated_loss"] = money(abs(check.gain))
        result["estimated_tax"] = money(check.tax)
    if manager.kind_of(ticker) == "stock":
        rules = manager.portfolio.rules
        result["limit_for_one_stock"] = percent(rules.max_stock_pct)
        if args.side == "buy" and manager.is_pick(ticker):
            result["limit_for_one_pick"] = percent(rules.max_one_pick_pct)
            result["limit_for_all_picks"] = percent(rules.max_all_picks_pct)
    return result


def _ranking(stocks: Stocks) -> Snapshot:
    if stocks.snapshot is None:
        raise ToolError("No stock ranking has been made yet.")
    return stocks.snapshot


def _pick_rules(manager: Manager) -> str:
    rules = manager.portfolio.rules
    if rules.max_all_picks_pct == 0:
        return "Your rules allow no new single-stock picks."
    return (
        f"Your rules limit one pick to {percent(rules.max_one_pick_pct)} of the portfolio and "
        f"all picks together to {percent(rules.max_all_picks_pct)}."
    )


def _measure(m: Measure) -> Result:
    return {"figure": f"{m.percent:.1f}%", "beats": f"{m.place}% of ranked companies"}


def _row(r: StockRow) -> Result:
    return {
        "rank": r.rank,
        "ticker": r.ticker,
        "name": r.name,
        "score_out_of_100": r.score,
        "cash_return": _measure(r.value),
        "gross_profit_on_assets": _measure(r.quality),
        "past_year_price_change": _measure(r.momentum),
        "figures_filed": day(r.filed),
    }


def rank_stocks(manager: Manager, stocks: Stocks, args: RankInput) -> Result:
    ranking = _ranking(stocks)
    return {
        "prices_as_of": day(ranking.as_of),
        "companies_ranked": len(ranking.rows),
        "companies": "invented for the demo" if ranking.source == "invented" else "real",
        "top": [_row(r) for r in ranking.rows[: args.count]],
        "what_it_means": ranking.notice,
        "rules_on_picks": _pick_rules(manager),
    }


def look_up_stock(manager: Manager, stocks: Stocks, args: LookUpInput) -> Result:
    ranking = _ranking(stocks)
    row = ranking.find(args.ticker)
    if row is None:
        raise ToolError(
            f"{args.ticker.upper()} isn't ranked. Funds, foreign companies, banks, insurers and "
            "companies missing a figure the rules need are left out."
        )
    result: Result = _row(row) | {
        "prices_as_of": day(ranking.as_of),
        "companies_ranked": len(ranking.rows),
        "what_it_means": ranking.notice,
        "rules_on_picks": _pick_rules(manager),
    }
    note = stocks.note_for(row.ticker)
    if note is None:
        return result | {"research_note": "none written yet"}
    return result | {
        "research_note": {
            "case_for": [p.point for p in note.case_for],
            "case_against": [p.point for p in note.case_against],
            "flag": note.flag_reason.point if note.flag_reason else "none",
            "newest_report_read": day(note.newest_report),
        }
    }


def _definition(name: str, description: str, properties: dict[str, Any]) -> ToolParam:
    # strict: the API holds the model to this schema. Pydantic still checks it below.
    return {
        "name": name,
        "description": description,
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


_ACCOUNT = {
    "type": "string",
    "description": "The account's name, as a tool or the person wrote it",
}
_AMOUNT = {"type": "number", "description": "Dollars."}

DEFINITIONS: list[ToolParam] = [
    _definition(
        "review_portfolio",
        "Where the portfolio stands: the mix, each account's split against its target, single "
        "stocks counting what funds hold of them, fees, the owner's rules and any rule that is "
        "broken now. Call it for general questions, and to learn the account names.",
        {},
    ),
    _definition(
        "plan_new_money",
        "Splits new cash between an account's funds to close its drift, without selling. Call it "
        "for 'where should this money go' questions about one account.",
        {"account": _ACCOUNT, "amount": _AMOUNT},
    ),
    _definition(
        "check_trade",
        "Checks one buy or sell against every rule and estimates the tax on a sale. Call it "
        "whenever the person names a trade. The verdict is final. 'allowed' means no rule is "
        "broken, not that the trade is a good idea.",
        {
            "side": {"type": "string", "enum": ["buy", "sell"]},
            "ticker": {"type": "string", "description": "The ticker symbol, in capitals."},
            "amount": _AMOUNT,
            "account": _ACCOUNT,
        },
    ),
    _definition(
        "rank_stocks",
        "The top of the stock ranking, which fixed rules make from cash return, gross profit on "
        "assets and past-year price change. Call it when the person asks what ranks highest.",
        {"count": {"type": "integer", "description": "How many to list, 1 to 10."}},
    ),
    _definition(
        "look_up_stock",
        "One stock's rank, the measures behind it, and its research note if there is one. Call "
        "it when the person asks about a company's rank or what its filings say.",
        {"ticker": {"type": "string", "description": "The ticker symbol, in capitals."}},
    ),
]


@dataclass(frozen=True)
class ToolCall:
    name: str
    input: dict[str, Any]
    result: Result
    ok: bool

    @property
    def verdict(self) -> Verdict | None:
        if self.ok and self.name == "check_trade":
            verdict: Verdict = self.result["verdict"]
            return verdict
        return None

    def result_text(self) -> str:
        return json.dumps(self.result)


def _bind[T: BaseModel](
    model: type[T], run: Callable[[Manager, T], Result]
) -> Callable[[Manager, Stocks, dict[str, Any]], Result]:
    return lambda manager, _, raw: run(manager, model.model_validate(raw))


def _bind_stocks[T: BaseModel](
    model: type[T], run: Callable[[Manager, Stocks, T], Result]
) -> Callable[[Manager, Stocks, dict[str, Any]], Result]:
    return lambda manager, stocks, raw: run(manager, stocks, model.model_validate(raw))


_RUNNERS = {
    "review_portfolio": _bind(ReviewInput, review_portfolio),
    "plan_new_money": _bind(NewMoneyInput, plan_new_money),
    "check_trade": _bind(TradeInput, check_trade),
    "rank_stocks": _bind_stocks(RankInput, rank_stocks),
    "look_up_stock": _bind_stocks(LookUpInput, look_up_stock),
}


def run_tool(
    manager: Manager, name: str, raw: dict[str, Any], stocks: Stocks | None = None
) -> ToolCall:
    """Run one call. A bad call comes back as an error the model can correct."""
    runner = _RUNNERS.get(name)
    if runner is None:
        return ToolCall(name, raw, {"error": f"There is no tool named {name!r}."}, ok=False)
    try:
        return ToolCall(name, raw, runner(manager, stocks or Stocks(), raw), ok=True)
    except ToolError as error:
        message = str(error)
    except ValidationError as error:
        message = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or 'input'}: {e['msg']}" for e in error.errors()
        )
    return ToolCall(name, raw, {"error": message}, ok=False)
