"""The paper record. Each test is a way a track record could be faked or go wrong."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from engine.notes import Flag, Note, Point
from engine.stocks import Snapshot
from research.backtest import Settings
from research.invented import invented_snapshot
from research.paper import PaperError, Record, choose, first_open_after, follow
from sources.prices import CLOCK

#: Monday January 4, 2027, 8:00 in New York: before the open.
NOW = datetime(2027, 1, 4, 13, 0, tzinfo=UTC)
SMALL = Settings(buy_top=2, keep_top=3)
WHY = Point(
    point="p", quote="q", section="s", form="10-Q", filed=date(2027, 1, 4), url="https://x.test"
)


def ranking(*order: str, made: datetime = NOW) -> Snapshot:
    rows = invented_snapshot(NOW.date()).rows
    picked = [
        r.model_copy(update={"ticker": t, "rank": i})
        for i, (t, r) in enumerate(zip(order, rows, strict=False), 1)
    ]
    return invented_snapshot(NOW.date()).model_copy(
        update={"source": "live", "made_at": made, "rows": picked}
    )


def note(ticker: str, flag: Flag = "none", made: datetime = NOW) -> Note:
    return Note(
        ticker=ticker,
        name=ticker,
        made_at=made,
        model="m",
        cost_usd=0,
        reports=["A"],
        newest_report=date(2027, 1, 4),
        not_read=[],
        case_for=[],
        case_against=[],
        flag=flag,
        flag_reason=WHY if flag != "none" else None,
    )


@pytest.fixture
def record(tmp_path: Path) -> Record:
    return Record(tmp_path / "paper.jsonl")


def test_a_holding_is_kept_until_it_falls_well_down() -> None:
    assert choose(["A", "B", "C", "D"], [], SMALL) == ["A", "B"]
    assert choose(["A", "B", "C", "D"], ["C", "D"], SMALL) == ["C", "A"]


def test_picks_need_a_current_note_each(record: Record) -> None:
    with pytest.raises(PaperError, match=r"note for: B$"):
        record.add(ranking("A", "B"), lambda t: note(t) if t == "A" else None, NOW, SMALL)
    old = NOW - timedelta(days=60)
    with pytest.raises(PaperError, match="A, B"):
        record.add(ranking("A", "B"), lambda t: note(t, made=old), NOW, SMALL)
    assert record.entries() == []


def test_picks_can_be_recorded_free_without_notes(record: Record) -> None:
    entry = record.add(ranking("A", "B"), None, NOW, SMALL)
    # Not the same as notes that flagged nothing.
    assert entry["rules"] == ["A", "B"] and entry["flags"] is None
    report = follow(
        record.entries(),
        [date(2027, 1, 4), date(2027, 1, 29)],
        opens=lambda _: {"A": 10, "B": 10, CLOCK: 100},
        closes=lambda _: {"A": 12, "B": 5, CLOCK: 110},
    )
    assert {x.name: x.value for x in report.lines} == pytest.approx(
        {"rules": 84.915, "index": 109.89}, abs=0.006
    )


@pytest.mark.parametrize("first, then", [(None, note), (note, None)])
def test_a_record_cannot_start_or_stop_using_notes(
    record: Record,
    first: Callable[[str], Note] | None,
    then: Callable[[str], Note] | None,
) -> None:
    later = NOW + timedelta(days=30)
    record.add(ranking("A", "B"), first, NOW, SMALL)
    with pytest.raises(PaperError, match="has to carry on"):
        record.add(ranking("A", "B", made=later), then, later, SMALL)


def test_a_month_can_be_recorded_once(record: Record) -> None:
    record.add(ranking("A", "B"), note, NOW, SMALL)
    with pytest.raises(PaperError, match="already recorded"):
        record.add(ranking("C", "D"), note, NOW + timedelta(days=1), SMALL)


def test_old_or_invented_rankings_are_refused(record: Record) -> None:
    with pytest.raises(PaperError, match="too old"):
        record.add(ranking("A", "B", made=NOW - timedelta(days=6)), note, NOW, SMALL)
    with pytest.raises(PaperError, match="live"):
        record.add(invented_snapshot(NOW.date()), note, NOW, SMALL)


@pytest.mark.parametrize("change", ['"A"', '"2027-01"'])
def test_changing_an_old_pick_is_caught(record: Record, tmp_path: Path, change: str) -> None:
    record.add(ranking("A", "B"), note, NOW, SMALL)
    path = tmp_path / "paper.jsonl"
    path.write_text(path.read_text().replace(change, '"Z"'))
    with pytest.raises(PaperError, match="was changed"):
        record.entries()


def test_removing_an_old_entry_is_caught(record: Record, tmp_path: Path) -> None:
    later = NOW + timedelta(days=30)
    record.add(ranking("A", "B"), note, NOW, SMALL)
    record.add(ranking("A", "B", made=later), lambda t: note(t, made=later), later, SMALL)
    path = tmp_path / "paper.jsonl"
    path.write_text(path.read_text().splitlines()[1] + "\n")
    with pytest.raises(PaperError, match="was changed"):
        record.entries()


def test_picks_count_from_the_next_open_not_one_already_past() -> None:
    days = [date(2027, 1, 4), date(2027, 1, 5)]
    assert first_open_after(NOW, days) == days[0]
    assert first_open_after(NOW + timedelta(hours=2), days) == days[1]  # 10:00, already open
    assert first_open_after(NOW + timedelta(days=3), days) is None


def test_the_three_portfolios(record: Record) -> None:
    flags: dict[str, Flag] = {"B": "accounting"}
    record.add(ranking("A", "B"), lambda t: note(t, flags.get(t, "none")), NOW, SMALL)
    days = [date(2027, 1, 4), date(2027, 1, 29)]
    report = follow(
        record.entries(),
        days,
        opens=lambda _: {"A": 10, "B": 10, CLOCK: 100},
        closes=lambda _: {"A": 12, "B": 5, CLOCK: 110},
    )
    values = {x.name: x.value for x in report.lines}
    # Half in each for the rules; all in A without the flagged one. A tenth of a percent cost.
    expected = {"rules": 84.915, "rules_without_flagged": 119.88, "index": 109.89}
    assert values == pytest.approx(expected, abs=0.006)
    assert report.started == days[0] and report.needs_checking == []
    assert report.record == record.entries()[-1]["fingerprint"]


def test_a_holding_that_stops_trading_is_reported(record: Record) -> None:
    record.add(ranking("A", "B"), note, NOW, SMALL)
    report = follow(
        record.entries(),
        [date(2027, 1, 4), date(2027, 1, 29)],
        opens=lambda _: {"A": 10, "B": 10, CLOCK: 100},
        closes=lambda _: {"A": 10, CLOCK: 100},
    )
    assert report.needs_checking == ["B"]
    assert report.lines[0].value == 99.9


def test_nothing_is_valued_before_the_first_open(record: Record) -> None:
    record.add(ranking("A", "B"), note, NOW, SMALL)
    with pytest.raises(PaperError, match="no market day"):
        follow(record.entries(), [date(2026, 12, 31)], lambda _: {}, lambda _: {})
