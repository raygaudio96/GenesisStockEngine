"""Plain answers written by code: every headline, and the whole reply when the model fails."""

from __future__ import annotations

from typing import Any

from engine.manager import Manager
from engine.tools import ReviewInput, ToolCall, review_portfolio


def headline(verdict: str) -> str:
    return {
        "allowed": "That stays inside your rules.",
        "blocked": "That breaks one of your rules.",
        "mixed": "Some of those break your rules.",
    }.get(verdict, "")


def _trade(r: dict[str, Any]) -> str:
    text = f"I checked this trade: {r['trade']}. "
    text += " ".join(r["rules_broken"]) or "It breaks no rule, which doesn't make it a good idea."
    if "estimated_tax" in r:
        text += f" Estimated tax: {r['estimated_tax']}."
    return text


def _new_money(r: dict[str, Any]) -> str:
    buys = " and ".join(f"{b['amount']} of {b['ticker']}" for b in r["buys"])
    return f"For {r['amount']} in {r['account']}, buy {buys}. Nothing needs to be sold."


def _review(r: dict[str, Any]) -> str:
    return f"You have {r['invested']} invested. " + " ".join(r["issues"])


def _rank(r: dict[str, Any]) -> str:
    top = ", ".join(f"{s['rank']}. {s['name']} ({s['ticker']})" for s in r["top"])
    return f"Ranked highest as of {r['prices_as_of']}: {top}. {r['what_it_means']}"


def _look_up(r: dict[str, Any]) -> str:
    return (
        f"{r['name']} ({r['ticker']}) ranks {r['rank']} of {r['companies_ranked']}. "
        f"{r['what_it_means']} {r['rules_on_picks']}"
    )


_WRITERS = {
    "rank_stocks": _rank,
    "look_up_stock": _look_up,
    "check_trade": _trade,
    "plan_new_money": _new_money,
    "review_portfolio": _review,
}


def write(manager: Manager, calls: list[ToolCall], verdict: str) -> tuple[str, str]:
    """A headline and explanation from the tool results, or from a review if there are none."""
    if calls:
        first = headline(verdict) or "Here are the numbers."
        return first, " ".join(_WRITERS[c.name](c.result) for c in calls)
    review = review_portfolio(manager, ReviewInput())
    return (
        "I couldn't work through that question.",
        "Here is where things stand instead. " + _review(review),
    )
