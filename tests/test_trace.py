"""What tracing may keep. The real-question case is a privacy promise."""

from __future__ import annotations

import logging
from typing import Any

import pytest
from conftest import ScriptedClient, message, reply, tool_use

from engine.agent import Agent
from engine.config import ModelSettings
from engine.sample import sample_portfolio
from engine.trace import Trace


class FakeLangfuse:
    def __init__(self) -> None:
        self.sent: list[Any] = []
        self.flushed = False

    def start_observation(self, **kwargs: Any) -> FakeLangfuse:
        self.sent.append(kwargs)
        return self

    def update(self, **kwargs: Any) -> None:
        self.sent.append(kwargs)

    def end(self) -> None: ...

    def flush(self) -> None:
        self.flushed = True


def ask(*, record_content: bool) -> FakeLangfuse:
    langfuse = FakeLangfuse()
    client = ScriptedClient(
        message(tool_use("check_trade", side="buy", ticker="FERN", amount=1500, account="Taxable")),
        reply("answer", "blocked", "FERN would be 3.3% of your portfolio."),
    )
    trace = Trace(record_content=record_content, langfuse=langfuse)
    Agent(client, ModelSettings()).ask("Can I buy $1,500 of FERN?", sample_portfolio(), trace)
    assert langfuse.flushed
    return langfuse


def test_real_questions_leave_no_content(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        kept = str(ask(record_content=False).sent) + caplog.text
    for private in ("FERN", "1500", "1,500", "$", "3.3", "Taxable"):
        assert private not in kept
    assert "claude-opus-5-6" in kept
    assert "cost_usd" in kept


def test_demo_questions_keep_content() -> None:
    kept = str(ask(record_content=True).sent)
    assert "FERN" in kept and "3.3%" in kept
