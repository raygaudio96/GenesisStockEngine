"""How figures are written, in one place, so tools, fallback and checker agree."""

from __future__ import annotations

from datetime import date
from decimal import ROUND_HALF_UP, Decimal


def money(amount: Decimal) -> str:
    sign = "-" if amount < 0 else ""
    return f"{sign}${f'{abs(amount):,.2f}'.removesuffix('.00')}"


def day(value: date) -> str:
    return f"{value:%B} {value.day}, {value.year}"


def percent(value: Decimal) -> str:
    text = f"{value.quantize(Decimal('0.1'), ROUND_HALF_UP):f}"
    return f"{text.removesuffix('.0')}%"
