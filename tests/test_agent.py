"""The tool loop, driven by scripted model replies. No network."""

from __future__ import annotations

import json
import logging

import anthropic
import httpx2
import pytest
from conftest import ScriptedClient, message, reply, tool_use

from engine.agent import Agent, Answer
from engine.config import Limits, ModelSettings
from engine.sample import sample_portfolio
from engine.trace import Trace

QUESTION = "Can I buy $1,500 of FERN in my taxable account?"
CHECK = tool_use("check_trade", side="buy", ticker="FERN", amount=1500, account="Taxable")
GOOD = "Buying $1,500 more takes FERN to 3.3% of your portfolio. Your limit is 3%."


def run(client: ScriptedClient, limits: Limits | None = None, question: str = QUESTION) -> Answer:
    settings = ModelSettings(limits=limits or Limits())
    return Agent(client, settings).ask(question, sample_portfolio(), Trace(record_content=False))


def test_a_good_answer_goes_through() -> None:
    client = ScriptedClient(message(CHECK), reply("answer", "blocked", GOOD))
    answer = run(client)
    assert answer.source == "model"
    assert answer.verdict == "blocked"
    assert answer.headline == "That breaks one of your rules."
    assert answer.explanation == GOOD
    assert [t.name for t in answer.tools] == ["check_trade"]
    assert answer.stats.model_calls == 2
    # Two calls of 1,000 tokens in at $4 and 100 out at $20 per million.
    assert answer.stats.cost_usd == pytest.approx(0.012)


def test_the_model_never_sees_the_whole_portfolio() -> None:
    client = ScriptedClient(message(CHECK), reply("answer", "blocked", GOOD))
    run(client)
    sent = json.dumps(client.requests, default=str)
    assert "Fernwood" not in sent and "17500" not in sent and "$17,500" not in sent


def test_history_is_only_ever_added_to() -> None:
    bad = reply("answer", "blocked", "You'd have $9,999.")
    client = ScriptedClient(message(CHECK), bad, reply("answer", "blocked", GOOD))
    run(client)
    first, second, third = (r["messages"] for r in client.requests)
    assert second[: len(first)] == first
    assert third[: len(second)] == second


def test_an_invented_figure_gets_one_retry() -> None:
    bad = reply("answer", "blocked", "You'd have $9,999 left.")
    client = ScriptedClient(message(CHECK), bad, reply("answer", "blocked", GOOD))
    answer = run(client)
    assert answer.source == "model"
    assert answer.stats.retried
    assert "$9,999" in client.requests[2]["messages"][-1]["content"]


def test_two_bad_drafts_fall_back_to_code() -> None:
    bad = reply("answer", "blocked", "You'd have $9,999 left.")
    answer = run(ScriptedClient(message(CHECK), bad, bad))
    assert answer.source == "fallback"
    assert answer.fallback_reason == "failed_review_twice"
    assert answer.verdict == "blocked"
    assert "$9,999" not in answer.explanation
    assert "limit for one pick" in answer.explanation


def test_the_model_cannot_change_the_verdict() -> None:
    client = ScriptedClient(message(CHECK), *[reply("answer", "allowed", "Go for it.")] * 2)
    answer = run(client)
    assert answer.verdict == "blocked"
    assert answer.source == "fallback"


def test_an_answer_needs_a_tool() -> None:
    client = ScriptedClient(*[reply("answer", "none", "You're in good shape.")] * 2)
    answer = run(client)
    assert answer.source == "fallback"
    assert answer.headline == "I couldn't work through that question."


def test_checks_that_disagree_are_mixed() -> None:
    small = tool_use("check_trade", side="buy", ticker="FERN", amount=1000, account="Taxable")
    small["id"] = "toolu_other"
    text = "$1,000 stays inside your rules. $1,500 goes over your 3% limit for one pick."
    answer = run(ScriptedClient(message(CHECK, small), reply("answer", "mixed", text)))
    assert (answer.source, answer.verdict) == ("model", "mixed")


def test_clarifying_needs_no_tool() -> None:
    client = ScriptedClient(reply("clarify", "none", "How much do you want to buy?"))
    answer = run(client, question="Can I buy more FERN?")
    assert (answer.kind, answer.source, answer.headline) == ("clarify", "model", "")


def test_a_bad_tool_call_can_be_corrected() -> None:
    wrong = tool_use("check_trade", side="buy", ticker="FERN", amount=1500, account="Savings")
    client = ScriptedClient(message(wrong), message(CHECK), reply("answer", "blocked", GOOD))
    answer = run(client)
    assert client.requests[1]["messages"][-1]["content"][0]["is_error"] is True
    assert answer.source == "model"
    assert len(answer.tools) == 1


@pytest.mark.parametrize("stop", ["max_tokens", "refusal", "schema_enforcement_failed"])
def test_tools_never_run_on_a_reply_that_was_cut_off(stop: str) -> None:
    answer = run(ScriptedClient(message(CHECK, stop=stop)))
    assert answer.fallback_reason == f"model_stopped:{stop}"
    assert answer.tools == []


def test_api_errors_fall_back_and_are_logged(caplog: pytest.LogCaptureFixture) -> None:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    error = anthropic.APIConnectionError(message="secret detail", request=request)
    with caplog.at_level(logging.INFO):
        answer = run(ScriptedClient(error))
    assert answer.fallback_reason == "api_error:APIConnectionError"
    assert "APIConnectionError" in caplog.text
    assert "secret detail" not in caplog.text


@pytest.mark.parametrize(
    ("limits", "reason"),
    [
        (Limits(max_model_calls=1), "model_call_limit"),
        (Limits(max_cost_usd=0.001), "cost_limit"),
        (Limits(max_tool_calls=0), "tool_call_limit"),
        (Limits(max_seconds=0), "time_limit"),
    ],
)
def test_every_limit_stops_the_loop(limits: Limits, reason: str) -> None:
    answer = run(ScriptedClient(message(CHECK), message(CHECK)), limits)
    assert answer.fallback_reason == reason


def test_unknown_models_are_refused() -> None:
    with pytest.raises(ValueError, match="no price"):
        ModelSettings(model="some-other-model")
