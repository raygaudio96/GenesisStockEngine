"""The record of every version tried, good or bad.

Trying twenty versions and reporting the best one is how a backtest lies. Each run is added to
a file that is committed with the code. Rules may be tried freely on the tuning years. The
test years can be used once, by a version that is already in the record.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any, Literal

from research import backtest, market, ranking
from research.backtest import Settings, Summary
from sources import sharadar

Period = Literal["tuning", "test"]
PERIODS: dict[Period, tuple[date, date]] = {
    "tuning": (date(1999, 1, 1), date(2014, 12, 31)),
    "test": (date(2015, 1, 1), date(2026, 12, 31)),
}


class SpentError(Exception):
    """The test years have been spent, or this version was never tried on the tuning years."""


def version_of(settings: Settings) -> str:
    """Changes when the settings or any of the code behind a result changes."""
    source = "".join(inspect.getsource(m) for m in (market, ranking, backtest, sharadar))
    text = json.dumps(asdict(settings), sort_keys=True) + source
    return hashlib.sha256(text.encode()).hexdigest()[:12]


class Ledger:
    def __init__(self, path: Path) -> None:
        self._path = path

    def rows(self) -> list[dict[str, Any]]:
        if not self._path.exists():
            return []
        return [json.loads(line) for line in self._path.read_text().splitlines() if line]

    def check(self, period: Period, settings: Settings) -> None:
        """Call before running. Raises if this run would spoil the test."""
        if period == "tuning":
            return
        rows = self.rows()
        if any(r["period"] == "test" for r in rows):
            raise SpentError("The test years have already been used. They can't be used again.")
        version = version_of(settings)
        if not any(r["version"] == version for r in rows):
            raise SpentError("Run this exact version on the tuning years first.")

    def add(
        self, period: Period, settings: Settings, summary: Summary, beaten: float, note: str
    ) -> None:
        self.check(period, settings)
        row = {
            "period": period,
            "version": version_of(settings),
            "note": note,
            "settings": asdict(settings),
            "summary": {k: round(v, 4) for k, v in asdict(summary).items()},
            "random_beaten": round(beaten, 3),
        }
        with self._path.open("a") as file:
            file.write(json.dumps(row) + "\n")
