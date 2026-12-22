"""The read-only tools the model may call.

Tools return figures already written out ("$2,500", "12.5%"). The model copies them instead of
formatting or adding, and the figure checker compares like with like.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal
from typing import Annotated, Any, Literal

from anthropic.types import ToolParam
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from engine.manager import Manager, Side, Split
from engine.portfolio import Account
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
) -> Callable[[Manager, dict[str, Any]], Result]:
    return lambda manager, raw: run(manager, model.model_validate(raw))


_RUNNERS = {
    "review_portfolio": _bind(ReviewInput, review_portfolio),
    "plan_new_money": _bind(NewMoneyInput, plan_new_money),
    "check_trade": _bind(TradeInput, check_trade),
}


def run_tool(manager: Manager, name: str, raw: dict[str, Any]) -> ToolCall:
    """Run one call. A bad call comes back as an error the model can correct."""
    runner = _RUNNERS.get(name)
    if runner is None:
        return ToolCall(name, raw, {"error": f"There is no tool named {name!r}."}, ok=False)
    try:
        return ToolCall(name, raw, runner(manager, raw), ok=True)
    except ToolError as error:
        message = str(error)
    except ValidationError as error:
        message = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or 'input'}: {e['msg']}" for e in error.errors()
        )
    return ToolCall(name, raw, {"error": message}, ok=False)
