"""Tracing: what happened on each question, how long it took and what it cost.

Two kinds of trace:
  - demo questions run on a made-up portfolio, so their text is recorded;
  - real questions record steps, timing, tokens and cost, and nothing the person typed,
    nothing a tool returned, and no dollar amount from their portfolio.
The choice is made once, here. Callers hand over everything and `_content` drops it.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Protocol

log = logging.getLogger("engine.trace")


class Observation(Protocol):
    """The part of a Langfuse observation used here."""

    def start_observation(self, **kwargs: Any) -> Any: ...
    def update(self, **kwargs: Any) -> Any: ...
    def end(self) -> Any: ...


class Trace:
    """One question. Always writes a log line; also writes to Langfuse when it is set up."""

    def __init__(self, *, record_content: bool, langfuse: Any | None = None) -> None:
        self.record_content = record_content
        self.steps: list[dict[str, Any]] = []
        self._started = time.monotonic()
        self._langfuse = langfuse
        self._root: Observation | None = None

    def _content(self, value: Any) -> Any:
        return value if self.record_content else None

    def start(self, question: str) -> None:
        if self._langfuse is not None:
            self._root = self._langfuse.start_observation(
                name="ask", as_type="agent", input=self._content(question)
            )

    @contextmanager
    def step(self, kind: str, name: str, content: Any = None) -> Iterator[dict[str, Any]]:
        """Time one step. The block fills in the dict it is given:
        `output` is content (dropped for real questions); `usage`, `cost_usd` and `status`
        are safe to keep."""
        filled: dict[str, Any] = {}
        began = time.monotonic()
        observation: Observation | None = None
        if self._root is not None:
            observation = self._root.start_observation(
                name=name, as_type=kind, input=self._content(content)
            )
        try:
            yield filled
        except Exception as error:
            filled["status"] = type(error).__name__
            raise
        finally:
            step = {
                "kind": kind,
                "name": name,
                "ms": round((time.monotonic() - began) * 1000),
                "status": filled.get("status", "ok"),
            }
            if "usage" in filled:
                step["usage"] = filled["usage"]
            if "cost_usd" in filled:
                step["cost_usd"] = filled["cost_usd"]
            self.steps.append(step)
            if observation is not None:
                extra: dict[str, Any] = {}
                if kind == "generation":
                    extra = {
                        "model": name,
                        "usage_details": filled.get("usage"),
                        "cost_details": {"total": filled.get("cost_usd", 0.0)},
                    }
                observation.update(
                    output=self._content(filled.get("output")),
                    metadata={"status": step["status"]},
                    **extra,
                )
                observation.end()

    def finish(self, *, summary: dict[str, Any], output: Any = None) -> None:
        """`summary` must hold only safe facts: counts, names of outcomes, cost, time."""
        total = round((time.monotonic() - self._started) * 1000)
        log.info(json.dumps({"event": "ask", "ms": total, **summary, "steps": self.steps}))
        if self._root is not None:
            self._root.update(output=self._content(output), metadata=summary)
            self._root.end()
        if self._langfuse is not None:
            # A serverless function can be frozen as soon as it replies.
            self._langfuse.flush()


def langfuse_from_env() -> Any | None:
    """A Langfuse client when both keys are set, otherwise None."""
    if not (os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY")):
        return None
    from langfuse import Langfuse, is_langfuse_span

    # Only spans made here are exported, so no other library's tracing can add content.
    return Langfuse(should_export_span=is_langfuse_span)
