"""Settings and limits. Everything that costs money has a cap here."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal, cast, get_args

from anthropic.types import Usage

Effort = Literal["low", "medium", "high"]


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens."""

    input: float
    output: float
    cache_read: float
    cache_write: float


#: Anthropic list prices, checked 2026-12-22. A model without a price can't be used,
#: because its cost couldn't be capped.
PRICES = {
    "claude-opus-5-6": Price(4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-6": Price(2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": Price(0.10, 0.50, 0.01, 0.125),
}


def cost_of(model: str, usage: Usage) -> float:
    price = PRICES[model]
    return (
        usage.input_tokens * price.input
        + usage.output_tokens * price.output
        + (usage.cache_read_input_tokens or 0) * price.cache_read
        + (usage.cache_creation_input_tokens or 0) * price.cache_write
    ) / 1_000_000


@dataclass(frozen=True)
class Limits:
    max_model_calls: int = 6
    max_tool_calls: int = 8
    max_output_tokens: int = 3_000
    max_cost_usd: float = 0.10
    max_seconds: float = 90.0


@dataclass(frozen=True)
class ModelSettings:
    model: str = "claude-opus-5-6"
    effort: Effort = "medium"
    limits: Limits = Limits()

    def __post_init__(self) -> None:
        if self.model not in PRICES:
            raise ValueError(f"no price is set for model {self.model!r}; add it to PRICES")
        if self.effort not in get_args(Effort):
            raise ValueError(f"effort must be one of {get_args(Effort)}")

    @classmethod
    def from_env(cls) -> ModelSettings:
        return cls(
            model=os.environ.get("ENGINE_MODEL", cls.model),
            effort=cast(Effort, os.environ.get("ENGINE_EFFORT", cls.effort)),
        )
