"""A saved ranking, as the API serves it."""

from __future__ import annotations

import os
from datetime import date, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

NOTICE = (
    "Ranked by fixed rules that haven't been tested on past data yet. A high rank isn't a "
    "forecast or a recommendation. For research and paper picks only."
)


class _Saved(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Measure(_Saved):
    #: The figure itself, as a percent.
    percent: float
    #: Where it falls among the ranked companies, 0 to 100.
    place: int


class StockRow(_Saved):
    rank: int
    ticker: str
    name: str
    cik: int
    score: int
    #: Free cash flow / market value.
    value: Measure
    #: Gross profit / assets.
    quality: Measure
    #: Price change over the past year, skipping the last month.
    momentum: Measure
    market_cap: int
    #: When the figures behind it were filed.
    filed: date


class Snapshot(_Saved):
    #: The trading day whose closing prices were used.
    as_of: date
    made_at: datetime
    source: Literal["live", "invented"]
    notice: str = NOTICE
    #: The largest companies looked at, and how many had every figure the rules need.
    considered: int
    left_out: dict[str, int]
    rows: list[StockRow]

    def find(self, ticker: str) -> StockRow | None:
        wanted = ticker.strip().upper().replace("-", ".")
        return next((r for r in self.rows if r.ticker == wanted), None)


class PaperLine(_Saved):
    #: "rules_without_flagged" is there only when the picks were recorded with research notes.
    name: Literal["rules", "rules_without_flagged", "index"]
    #: What $100 put in at the start is worth.
    value: float
    holdings: list[str]


class PaperReport(_Saved):
    """Paper portfolios that started together. No money is involved."""

    started: date
    as_of: date
    months: int
    lines: list[PaperLine]
    #: Holdings with no price on the last day: bought out, renamed or failed. Their last known
    #: price is used until someone checks.
    needs_checking: list[str]
    #: The last entry's fingerprint. It changes if any past pick is altered.
    record: str


def data_dir() -> Path:
    return Path(os.environ.get("GENESIS_DATA_DIR", "data"))


def save(path: Path, saved: BaseModel) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Written beside it and swapped in, so the API never reads half a file.
    draft = path.with_suffix(".tmp")
    draft.write_text(saved.model_dump_json(indent=1))
    draft.replace(path)
    return path


def load_snapshot() -> Snapshot | None:
    path = data_dir() / "ranking.json"
    return Snapshot.model_validate_json(path.read_text()) if path.exists() else None


def save_snapshot(snapshot: Snapshot) -> Path:
    return save(data_dir() / "ranking.json", snapshot)


def load_paper() -> PaperReport | None:
    path = data_dir() / "paper.json"
    return PaperReport.model_validate_json(path.read_text()) if path.exists() else None
