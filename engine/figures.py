"""The figure checker: every number in an explanation must come from a tool or the question.

It reads the same way from both sides. Pull the figures out of the tool results, pull them out
of the model's text, and report whatever the text has that the results don't.

What it can't catch: a real figure used for the wrong thing ("$1,500 left" when $1,500 is the
minimum). The verdict comes from code for that reason, and the evals cover the rest.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal

_MONTHS = [date(2000, m, 1).strftime("%B").lower() for m in range(1, 13)]
_MONTH = r"(?P<month>" + "|".join(f"{m[:3]}(?:{m[3:]})?" for m in _MONTHS) + r"|sept)\.?"
_NUMBER = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_SCALE = {"k": 1_000, "thousand": 1_000, "grand": 1_000, "m": 1_000_000, "million": 1_000_000}
_SCALED = rf"(?P<number>{_NUMBER})(?:\s?(?P<scale>k|m|thousand|grand|million)\b)?"
_MINUS = r"(?P<minus>(?:-|\u2212|\bnegative |\bminus )\s?)?"

_ISO_DATE = re.compile(r"\b(?P<year>\d{4})-(?P<m>\d{2})-(?P<day>\d{2})\b")
_SLASH_DATE = re.compile(r"\b(?P<m>\d{1,2})/(?P<day>\d{1,2})(?:/(?P<year>\d{4}|\d{2}))?\b")
_MONTH_DAY = re.compile(
    rf"\b{_MONTH}\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\b(?!,\d{{3}})(?:,?\s+(?P<year>\d{{4}})\b)?",
    re.I,
)
_DAY_MONTH = re.compile(
    rf"\b(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH}\b(?:,?\s+(?P<year>\d{{4}})\b)?",
    re.I,
)
_MONTH_YEAR = re.compile(rf"\b{_MONTH}\s+(?:of\s+)?(?P<year>\d{{4}})\b", re.I)
_MONEY = re.compile(rf"{_MINUS}(?:US)?\$\s?(?P<inner>-)?{_SCALED}", re.I)
_MONEY_WORDS = re.compile(rf"{_MINUS}\b{_SCALED}\s+(?:dollars|bucks)\b", re.I)
_PERCENT = re.compile(rf"{_MINUS}(?P<number>{_NUMBER})\s?(?:%|percent\b)", re.I)
_BARE = re.compile(rf"(?<![\w.]){_SCALED}", re.I)
_SPELLED = re.compile(
    r"\b(?:(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\w+teen|twenty|"
    r"thirty|forty|fifty|sixty|seventy|eighty|ninety|a|few|couple|hundred|thousand|million|"
    r"and|of)[\s-]+)*(?:hundred|thousand|million|\w+ty|\w+teen|ten|twelve)\s+"
    r"(?:dollars|bucks|percent)\b",
    re.I,
)

#: Small bare numbers ("12 months", "2 options") are ordinary writing, not figures.
_SMALL = 31


@dataclass
class Figures:
    money: dict[Decimal, str] = field(default_factory=dict)
    percents: dict[Decimal, str] = field(default_factory=dict)
    numbers: dict[Decimal, str] = field(default_factory=dict)
    #: (year or None, month, day or None)
    dates: dict[tuple[int | None, int, int | None], str] = field(default_factory=dict)
    spelled: list[str] = field(default_factory=list)


def _value(match: re.Match[str]) -> Decimal:
    groups = match.groupdict()
    value = Decimal(groups["number"].replace(",", ""))
    if groups.get("scale"):
        value *= _SCALE[groups["scale"].lower()]
    return -value if groups.get("minus") or groups.get("inner") else value


def _month_number(name: str) -> int:
    return next(i for i, m in enumerate(_MONTHS, 1) if m.startswith(name.lower()[:3]))


def extract(text: str) -> Figures:
    found = Figures()

    def take(pattern: re.Pattern[str], handle: Callable[[re.Match[str]], None]) -> None:
        """Record each match, then blank it out so no later pattern reads it again."""
        nonlocal text

        def swap(match: re.Match[str]) -> str:
            handle(match)
            return " " * len(match.group())

        text = pattern.sub(swap, text)

    def add_date(match: re.Match[str]) -> None:
        g = match.groupdict()
        month = int(g["m"]) if g.get("m") else _month_number(g["month"])
        year = int(g["year"]) if g.get("year") else None
        if year is not None and year < 100:
            year += 2000
        day = int(g["day"]) if g.get("day") else None
        found.dates[(year, month, day)] = match.group().strip()

    def into(target: dict[Decimal, str]) -> Callable[[re.Match[str]], None]:
        def add(match: re.Match[str]) -> None:
            target[_value(match)] = match.group().strip()

        return add

    for pattern in (_ISO_DATE, _MONTH_DAY, _DAY_MONTH, _MONTH_YEAR, _SLASH_DATE):
        take(pattern, add_date)
    take(_MONEY, into(found.money))
    take(_MONEY_WORDS, into(found.money))
    take(_PERCENT, into(found.percents))
    take(_SPELLED, lambda match: found.spelled.append(match.group().strip()))
    take(_BARE, into(found.numbers))
    return found


def _known(value: Decimal, allowed: Iterable[Decimal]) -> bool:
    """Exact, or the same figure in whole units ("$4,217" for $4,216.80)."""
    if value != value.to_integral_value():
        return value in allowed
    return any(
        value in (a, a.quantize(Decimal(1), ROUND_HALF_UP), a.quantize(Decimal(1), ROUND_DOWN))
        for a in allowed
    )


def unsupported(text: str, sources: Iterable[str]) -> list[str]:
    """Figures in `text` that appear in none of the sources, as written."""
    used = extract(text)
    known = [extract(source) for source in sources]
    money = {v for k in known for v in k.money}
    percents = {v for k in known for v in k.percents}
    bare = {v for k in known for v in k.numbers}
    dates = [d for k in known for d in k.dates]

    def date_known(wanted: tuple[int | None, int, int | None]) -> bool:
        # A part left out on either side matches: "March 12" is fine for March 12, 2027.
        # A question's "March 2027" must not vouch for a particular day, though.
        year, month, day = wanted
        return any(
            m == month and (day is None or d == day) and (year is None or y in (None, year))
            for y, m, d in dates
        )

    problems = list(used.spelled)
    # A bare "2,500" in the question may come back as "$2,500", so money may match numbers.
    problems += [raw for v, raw in used.money.items() if not _known(v, money | bare)]
    problems += [raw for v, raw in used.percents.items() if not _known(v, percents | bare)]
    problems += [raw for d, raw in used.dates.items() if not date_known(d)]
    anything = money | percents | bare
    problems += [raw for v, raw in used.numbers.items() if v > _SMALL and not _known(v, anything)]
    return problems
