"""The tool loop: from a question to a checked answer.

    question -> model -> tools -> model -> review -> answer
                  ^________|        ^________| (one retry)

Written by hand because the interesting parts are the exits. Every way this can stop short
(limits, API errors, refusals, a reply that fails review) ends in the same place: a plain
answer built from whatever the tools returned, marked as a fallback with the reason.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import anthropic
from anthropic.types import (
    Message,
    MessageParam,
    OutputConfigParam,
    ToolResultBlockParam,
    Usage,
)
from pydantic import BaseModel, ConfigDict, ValidationError

from engine import fallback, figures, prompt, wording
from engine.config import PRICES, Limits, ModelSettings
from engine.manager import Manager
from engine.portfolio import Portfolio
from engine.tools import DEFINITIONS, ToolCall, run_tool
from engine.trace import Trace

log = logging.getLogger("engine.agent")

Kind = Literal["answer", "clarify", "out_of_scope"]
FinalVerdict = Literal["allowed", "blocked", "mixed", "none"]
MAX_EXPLANATION = 900


class Draft(BaseModel):
    """The model's final reply, before review."""

    model_config = ConfigDict(extra="forbid")
    kind: Kind
    verdict: FinalVerdict
    explanation: str


class ToolRecord(BaseModel):
    name: str
    input: dict[str, Any]
    result: dict[str, Any]


class Stats(BaseModel):
    model: str
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    duration_ms: int = 0
    retried: bool = False


class Answer(BaseModel):
    kind: Kind
    #: Decided by code. The model has to agree with it, and can't set it.
    verdict: FinalVerdict
    headline: str
    explanation: str
    source: Literal["model", "fallback"]
    fallback_reason: str | None = None
    #: The working: each tool call that succeeded, in order.
    tools: list[ToolRecord]
    stats: Stats


class _Stop(Exception):
    """The model can't finish this question. Carries the reason for the fallback."""


@dataclass
class _Run:
    manager: Manager
    question: str
    calls: list[ToolCall] = field(default_factory=list)

    @property
    def verdict(self) -> FinalVerdict:
        verdicts = {c.verdict for c in self.calls if c.verdict is not None}
        if not verdicts:
            return "none"
        return verdicts.pop() if len(verdicts) == 1 else "mixed"

    @property
    def useful(self) -> list[ToolCall]:
        return [c for c in self.calls if c.ok]


def review(draft: Draft, run: _Run) -> list[str]:
    """What's wrong with a draft, in words the model can act on. Empty means it can be sent."""
    problems = []
    if draft.kind == "answer" and not run.useful:
        problems.append('kind is "answer" but no tool returned a result')
    if draft.verdict != run.verdict:
        problems.append(f'verdict is "{draft.verdict}" but the tools say "{run.verdict}"')
    if not draft.explanation.strip():
        problems.append("the explanation is empty")
    if len(draft.explanation) > MAX_EXPLANATION:
        problems.append(f"the explanation is over {MAX_EXPLANATION} characters")
    sources = [c.result_text() for c in run.useful]
    sources += [run.question, wording.day(run.manager.portfolio.as_of)]
    unsupported = figures.unsupported(draft.explanation, sources)
    if unsupported:
        problems.append("figures that no tool returned: " + ", ".join(unsupported))
    return problems


def cost_of(model: str, usage: Usage) -> float:
    price = PRICES[model]
    return (
        usage.input_tokens * price.input
        + usage.output_tokens * price.output
        + (usage.cache_read_input_tokens or 0) * price.cache_read
        + (usage.cache_creation_input_tokens or 0) * price.cache_write
    ) / 1_000_000


class Agent:
    def __init__(self, client: anthropic.Anthropic, settings: ModelSettings) -> None:
        self._client = client
        self._settings = settings

    def ask(self, question: str, portfolio: Portfolio, trace: Trace) -> Answer:
        began = time.monotonic()
        run = _Run(Manager(portfolio), question)
        stats = Stats(model=self._settings.model)
        trace.start(question)

        reason: str | None = None
        draft: Draft | None = None
        try:
            draft = self._loop(run, stats, trace, deadline=began + self._limits.max_seconds)
        except _Stop as stop:
            reason = str(stop)
            log.warning("fallback used: %s", reason)

        if draft is not None:
            answer = Answer(
                kind=draft.kind,
                verdict=run.verdict,
                headline=fallback.headline(run.verdict),
                explanation=draft.explanation.strip(),
                source="model",
                tools=_records(run),
                stats=stats,
            )
        else:
            headline, explanation = fallback.write(run.manager, run.useful, run.verdict)
            answer = Answer(
                kind="answer",
                verdict=run.verdict,
                headline=headline,
                explanation=explanation,
                source="fallback",
                fallback_reason=reason,
                tools=_records(run),
                stats=stats,
            )
        stats.duration_ms = round((time.monotonic() - began) * 1000)
        trace.finish(
            summary={
                "model": stats.model,
                "kind": answer.kind,
                "source": answer.source,
                "fallback_reason": reason,
                "retried": stats.retried,
                "model_calls": stats.model_calls,
                "tool_calls": len(run.calls),
                "cost_usd": stats.cost_usd,
            },
            output={"headline": answer.headline, "explanation": answer.explanation},
        )
        return answer

    @property
    def _limits(self) -> Limits:
        return self._settings.limits

    def _loop(self, run: _Run, stats: Stats, trace: Trace, deadline: float) -> Draft:
        opening = prompt.first_message(run.question, wording.day(run.manager.portfolio.as_of))
        messages: list[MessageParam] = [{"role": "user", "content": opening}]
        while True:
            reply = self._call_model(messages, stats, trace, deadline)
            # Append-only, thinking blocks included: the API rejects an edited history.
            messages.append({"role": "assistant", "content": reply.content})

            if reply.stop_reason == "tool_use":
                messages.append({"role": "user", "content": self._run_tools(reply, run, trace)})
                continue
            if reply.stop_reason != "end_turn":
                # max_tokens, refusal, schema_enforcement_failed: the content can't be trusted.
                raise _Stop(f"model_stopped:{reply.stop_reason}")

            draft, problems = self._read_draft(reply, run, trace)
            if draft is not None and not problems:
                return draft
            if stats.retried:
                raise _Stop("failed_review_twice")
            stats.retried = True
            messages.append({"role": "user", "content": prompt.retry_message(problems)})

    def _call_model(
        self, messages: list[MessageParam], stats: Stats, trace: Trace, deadline: float
    ) -> Message:
        limits = self._limits
        remaining = deadline - time.monotonic()
        if stats.model_calls >= limits.max_model_calls:
            raise _Stop("model_call_limit")
        if stats.cost_usd >= limits.max_cost_usd:
            raise _Stop("cost_limit")
        if remaining <= 1:
            raise _Stop("time_limit")
        stats.model_calls += 1
        try:
            with trace.step("generation", stats.model, messages[-1]["content"]) as step:
                reply: Message = self._client.messages.create(
                    model=stats.model,
                    max_tokens=limits.max_output_tokens,
                    system=prompt.SYSTEM,
                    tools=DEFINITIONS,
                    messages=messages,
                    output_config=OutputConfigParam(
                        effort=self._settings.effort, format=prompt.REPLY_FORMAT
                    ),
                    cache_control={"type": "ephemeral"},
                    timeout=remaining,
                )
                cost = cost_of(stats.model, reply.usage)
                step["output"] = [b.model_dump(mode="json") for b in reply.content]
                step["status"] = reply.stop_reason or "unknown"
                step["cost_usd"] = cost
                step["usage"] = {
                    "input": reply.usage.input_tokens,
                    "output": reply.usage.output_tokens,
                    "cache_read_input_tokens": reply.usage.cache_read_input_tokens or 0,
                    "cache_creation_input_tokens": reply.usage.cache_creation_input_tokens or 0,
                }
        except anthropic.APIError as error:
            # The SDK has already retried what's worth retrying. Log the kind and request id,
            # never the message: it can quote the request.
            log.error(
                "model call failed: %s request_id=%s",
                type(error).__name__,
                getattr(error, "request_id", None),
            )
            raise _Stop(f"api_error:{type(error).__name__}") from error
        stats.cost_usd = round(stats.cost_usd + cost, 6)
        stats.input_tokens += sum(v for k, v in step["usage"].items() if k != "output")
        stats.output_tokens += reply.usage.output_tokens
        return reply

    def _run_tools(self, reply: Message, run: _Run, trace: Trace) -> list[ToolResultBlockParam]:
        results: list[ToolResultBlockParam] = []
        for block in reply.content:
            if block.type != "tool_use":
                continue
            if len(run.calls) >= self._limits.max_tool_calls:
                raise _Stop("tool_call_limit")
            with trace.step("tool", block.name, block.input) as step:
                call = run_tool(run.manager, block.name, dict(block.input))
                step["output"] = call.result
                step["status"] = "ok" if call.ok else "rejected"
            run.calls.append(call)
            results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": call.result_text(),
                    "is_error": not call.ok,
                }
            )
        return results

    def _read_draft(
        self, reply: Message, run: _Run, trace: Trace
    ) -> tuple[Draft | None, list[str]]:
        texts = [b.text for b in reply.content if b.type == "text"]
        with trace.step("guardrail", "review") as step:
            try:
                draft = Draft.model_validate(json.loads(texts[-1]))
            except (IndexError, ValueError, ValidationError):
                step["status"] = "unreadable"
                return None, ["the reply was not the JSON object asked for"]
            problems = review(draft, run)
            step["output"] = problems
            step["status"] = "failed" if problems else "passed"
            return draft, problems


def _records(run: _Run) -> list[ToolRecord]:
    return [ToolRecord(name=c.name, input=c.input, result=c.result) for c in run.useful]
