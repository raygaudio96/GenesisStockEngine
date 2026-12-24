"""The forward test: paper picks, recorded before the market opens, and what became of them.

    uv run --env-file .env python -m research.paper record
    uv run --env-file .env python -m research.paper report

Two portfolios start together: the ranking's picks and an S&P 500 fund. Both steps are free.

A third is optional: the picks without the stocks a research note flagged. Its gap to the first
is what the model's reading was worth. The notes cost money, so it has to be asked for, and
from the first month, because adding it later would compare different stretches of time.

    uv run --env-file .env python -m research.paper notes    what the notes would cost
    uv run --env-file .env python -m research.paper notes --yes
    uv run --env-file .env python -m research.paper record --with-notes

Picks count from the first open after they were recorded, so they can't be made with
hindsight. Each entry carries the fingerprint of the one before it, so an old pick can't be
changed quietly. Publishing the latest fingerprint is enough to prove the whole record later.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import anthropic

from engine.config import ModelSettings
from engine.notes import Note, NoteError, Researcher, load_note, save_note
from engine.stocks import PaperLine, PaperReport, Snapshot, data_dir, load_snapshot, save
from research.backtest import Settings
from research.ledger import version_of
from research.live import NEW_YORK, last_finished_day
from sources.prices import CLOCK, PriceError, Prices
from sources.reading import sections_for
from sources.sec import Sec, SecError

OPENS = time(9, 30)
MAX_RANKING_AGE = timedelta(days=5)
MAX_NOTE_AGE = timedelta(days=45)

Entry = dict[str, Any]


class PaperError(Exception):
    pass


def choose(ranked: list[str], held: list[str], s: Settings) -> list[str]:
    """The backtest's rule: keep what is still near the top, then fill up from the very top."""
    kept = [t for t in ranked[: s.keep_top] if t in held]
    new = [t for t in ranked[: s.buy_top] if t not in held]
    return kept + new[: max(0, s.buy_top - len(kept))]


def fingerprint(entry: Entry) -> str:
    body = {k: v for k, v in entry.items() if k != "fingerprint"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


class Record:
    def __init__(self, path: Path) -> None:
        self._path = path

    def entries(self) -> list[Entry]:
        if not self._path.exists():
            return []
        rows: list[Entry] = [json.loads(x) for x in self._path.read_text().splitlines() if x]
        before = ""
        for row in rows:
            if row["previous"] != before or row["fingerprint"] != fingerprint(row):
                raise PaperError(f"the record was changed at the entry for {row['made_at'][:10]}")
            before = row["fingerprint"]
        return rows

    def picks_for(self, snapshot: Snapshot, settings: Settings) -> list[str]:
        entries = self.entries()
        held = entries[-1]["rules"] if entries else []
        return choose([r.ticker for r in snapshot.rows], held, settings)

    def add(
        self,
        snapshot: Snapshot,
        note_for: Callable[[str], Note | None] | None,
        now: datetime,
        settings: Settings | None = None,
    ) -> Entry:
        """Without `note_for`, the picks are recorded as not checked against any notes."""
        settings = settings or Settings()
        entries = self.entries()
        month = now.astimezone(NEW_YORK).strftime("%Y-%m")
        if snapshot.source != "live":
            raise PaperError("paper picks need a live ranking")
        if now - snapshot.made_at > MAX_RANKING_AGE:
            raise PaperError("the ranking is too old; run research.live again")
        if any(e["month"] == month for e in entries):
            raise PaperError(f"picks for {month} are already recorded, and can't be changed")
        if entries and (entries[0]["flags"] is None) != (note_for is None):
            began = "without" if note_for else "with"
            raise PaperError(f"this record began {began} notes, and has to carry on that way")

        picks = self.picks_for(snapshot, settings)
        flags = None if note_for is None else _flags(picks, snapshot, note_for, now)
        entry: Entry = {
            "month": month,
            "made_at": now.astimezone(UTC).isoformat(timespec="seconds"),
            "prices_as_of": str(snapshot.as_of),
            "version": version_of(settings),
            "settings": asdict(settings),
            "rules": picks,
            "flags": flags,
            "previous": entries[-1]["fingerprint"] if entries else "",
        }
        entry["fingerprint"] = fingerprint(entry)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a") as file:
            file.write(json.dumps(entry) + "\n")
        return entry


def _flags(
    picks: list[str], snapshot: Snapshot, note_for: Callable[[str], Note | None], now: datetime
) -> dict[str, str]:
    rows = {r.ticker: r for r in snapshot.rows}
    flags, missing = dict[str, str](), list[str]()
    for ticker in picks:
        note = note_for(ticker)
        if note is None or not is_current(note, rows[ticker].filed, now):
            missing.append(ticker)
        elif note.flag != "none":
            flags[ticker] = note.flag
    if missing:
        # An unread pick would look like one the notes had cleared.
        raise PaperError(f"no current research note for: {', '.join(missing)}")
    return flags


def is_current(note: Note, figures_filed: date, now: datetime) -> bool:
    """Recent, and written from a report at least as new as the one the ranking used."""
    return now - note.made_at <= MAX_NOTE_AGE and note.newest_report >= figures_filed


def first_open_after(moment: datetime, days: list[date]) -> date | None:
    return next((d for d in days if datetime.combine(d, OPENS, NEW_YORK) > moment), None)


@dataclass
class _Book:
    """One paper portfolio, starting at $100."""

    cost: float
    cash: float = 100.0
    shares: dict[str, float] = field(default_factory=dict)
    last: dict[str, float] = field(default_factory=dict)
    unpriced: set[str] = field(default_factory=set)

    def mark(self, prices: dict[str, float]) -> None:
        self.unpriced = {t for t in self.shares if t not in prices}
        self.last |= {t: prices[t] for t in self.shares if t in prices}

    @property
    def worth(self) -> float:
        return self.cash + sum(n * self.last[t] for t, n in self.shares.items())

    def trade_to(self, target: list[str], prices: dict[str, float]) -> None:
        self.mark(prices)
        for ticker in [t for t in self.shares if t not in target]:
            self.cash += self.shares.pop(ticker) * self.last[ticker] * (1 - self.cost)
        buys = [t for t in target if t not in self.shares and t in prices]
        if not buys:
            return
        each = min(self.cash / len(buys), self.worth / len(target))
        for ticker in buys:
            self.last[ticker] = prices[ticker]
            self.shares[ticker] = each * (1 - self.cost) / prices[ticker]
            self.cash -= each


def follow(
    entries: list[Entry],
    days: list[date],
    opens: Callable[[date], dict[str, float]],
    closes: Callable[[date], dict[str, float]],
) -> PaperReport:
    """Value the portfolios. Prices are split-adjusted and leave out dividends for all."""
    started = [(e, d) for e in entries if (d := first_open_after(_made(e), days)) is not None]
    if not started:
        raise PaperError("no market day has finished since the first picks were recorded")
    cost = started[0][0]["settings"]["cost"]
    rules, index = _Book(cost), _Book(cost)
    unflagged = None if started[0][0]["flags"] is None else _Book(cost)
    for entry, day in started:
        prices = opens(day)
        if CLOCK not in prices:
            raise PaperError(f"no prices for {day}")
        rules.trade_to(entry["rules"], prices)
        if unflagged:
            unflagged.trade_to([t for t in entry["rules"] if t not in entry["flags"]], prices)
        index.trade_to([CLOCK], prices)
    final = closes(days[-1])
    books = {"rules": rules, "index": index}
    if unflagged:
        books = {"rules": rules, "rules_without_flagged": unflagged, "index": index}
    for book in books.values():
        book.mark(final)
    return PaperReport(
        started=started[0][1],
        as_of=days[-1],
        months=len(started),
        lines=[
            PaperLine.model_validate(
                {"name": name, "value": round(b.worth, 2), "holdings": sorted(b.shares)}
            )
            for name, b in books.items()
        ],
        needs_checking=sorted(set().union(*(b.unpriced for b in books.values()))),
        record=entries[-1]["fingerprint"],
    )


def _made(entry: Entry) -> datetime:
    return datetime.fromisoformat(entry["made_at"])


# -- commands ------------------------------------------------------------------------------


def write_notes(snapshot: Snapshot, record: Record, now: datetime, go: bool) -> int:
    rows = {r.ticker: r for r in snapshot.rows}
    wanted = []
    for ticker in record.picks_for(snapshot, Settings()):
        note = load_note(ticker)
        if note is None or not is_current(note, rows[ticker].filed, now):
            wanted.append(rows[ticker])
    if not wanted:
        print("Every pick already has a current note.")
        return 0
    sec = Sec()
    researcher = Researcher(anthropic.Anthropic(max_retries=2), ModelSettings.from_env())
    total, failed = 0.0, 0
    for row in wanted:
        try:
            sections, not_read = sections_for(sec, row.cik)
            if not go:
                total += researcher.worst_cost(sections)
                continue
            note = researcher.write(row.ticker, row.name, sections, not_read)
        except (NoteError, SecError) as error:
            failed += 1
            print(f"  {row.ticker}: {error}")
            continue
        save_note(note)
        total += note.cost_usd
        print(f"  {row.ticker}: flag {note.flag}, ${note.cost_usd:.2f}")
    if not go:
        print(f"{len(wanted)} notes, at most ${total:.2f} if none needs a retry. Add --yes to run.")
        return 0
    print(f"{len(wanted) - failed} notes written for ${total:.2f}; {failed} failed.")
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Paper picks. No money is involved.")
    parser.add_argument("step", choices=["notes", "record", "report"])
    parser.add_argument("--yes", action="store_true", help="spend money on the notes")
    parser.add_argument(
        "--with-notes", action="store_true", help="also follow the picks no note flagged"
    )
    args = parser.parse_args()
    now, record = datetime.now(UTC), Record(data_dir() / "paper.jsonl")
    try:
        if args.step == "report":
            entries = record.entries()
            if not entries:
                raise PaperError("no picks are recorded yet")
            prices = Prices()
            since = _made(entries[0]).date() - timedelta(days=1)
            days = prices.trading_days(last_finished_day(now), since)
            report = follow(entries, days, prices.opens, prices.closes)
            save(data_dir() / "paper.json", report)
            print(f"$100 from {report.started} to {report.as_of}:")
            for line in report.lines:
                print(f"  {line.name:<22} ${line.value:.2f}")
            return 0
        snapshot = load_snapshot()
        if snapshot is None:
            raise PaperError("there is no ranking; run research.live first")
        if args.step == "notes":
            return write_notes(snapshot, record, now, args.yes)
        entry = record.add(snapshot, load_note if args.with_notes else None, now)
        checked = f"{len(entry['flags'])} flagged" if args.with_notes else "no notes used"
        print(f"Recorded {len(entry['rules'])} picks, {checked}.")
        print(f"Fingerprint: {entry['fingerprint']}")
        return 0
    except (PaperError, PriceError, SecError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
