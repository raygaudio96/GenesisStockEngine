from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from anthropic.types import Message

from engine.manager import Manager
from engine.sample import sample_portfolio


@pytest.fixture(scope="session")
def manager() -> Manager:
    return Manager(sample_portfolio())


@pytest.fixture(autouse=True)
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Tests never read or write the real data folder."""
    monkeypatch.setenv("GENESIS_DATA_DIR", str(tmp_path / "data"))
    return tmp_path / "data"


def tool_use(name: str, /, **args: Any) -> dict[str, Any]:
    return {"type": "tool_use", "id": f"toolu_{name}", "name": name, "input": args}


def message(*blocks: dict[str, Any], stop: str = "tool_use", input_tokens: int = 1000) -> Message:
    return Message.model_validate(
        {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-6",
            "content": list(blocks),
            "stop_reason": stop,
            "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": 100},
        }
    )


def reply(kind: str, verdict: str, explanation: str) -> Message:
    text = json.dumps({"kind": kind, "verdict": verdict, "explanation": explanation})
    return message({"type": "text", "text": text}, stop="end_turn")


class ScriptedClient:
    """Stands in for the Anthropic client: replays replies and keeps every request."""

    def __init__(self, *script: Message | Exception) -> None:
        self._script = list(script)
        self.requests: list[dict[str, Any]] = []

    @property
    def messages(self) -> ScriptedClient:
        return self

    def create(self, **kwargs: Any) -> Message:
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        step = self._script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step
