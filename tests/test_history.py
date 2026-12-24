"""Does real history load without letting in the future, dead companies' absence, or banks?"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import httpx2
import pytest

from research import history as command
from research.history import check_covers, run_period
from research.invented import invented_market
from research.ledger import PERIODS, Ledger
from sources import sharadar
from sources.sharadar import (
    History,
    HistoryError,
    Sharadar,
    filing,
    index_spells,
    make_stock,
    one_class_each,
    share_wrong,
)


def change(day: str, action: str, ticker: str) -> dict[str, Any]:
    return {"date": day, "action": action, "ticker": ticker}


CHANGES = [
    change("1998-01-05", "added", "OLD"),
    change("1998-03-31", "historical", "OLD"),
    change("1998-03-31", "historical", "DOOMED"),
    change("1998-05-01", "removed", "DOOMED"),
    change("1998-05-01", "added", "NEW"),
    change("1998-06-30", "historical", "OLD"),
    change("1998-06-30", "historical", "NEW"),
    change("1998-07-20", "current", "OLD"),
]
REPORT = {
    "datekey": "2020-05-01",
    "reportperiod": "2020-03-31",
    "gp": "40",
    "cor": "60",
    "assets": "200",
    "fcf": "10",
    "fxusd": "1",
}


def test_index_membership_follows_the_dated_changes() -> None:
    first, swap = date(1998, 3, 31), date(1998, 5, 1)
    spells = index_spells(CHANGES)
    assert spells == {"OLD": [(first, None)], "DOOMED": [(first, swap)], "NEW": [(swap, None)]}
    assert share_wrong(spells, CHANGES) == 0
    # A change that was never recorded shows up against the quarter-end lists.
    lost = [c for c in CHANGES if c["action"] != "removed"]
    assert share_wrong(index_spells(lost), lost) == 0.25


def test_only_one_share_class_counts_at_a_time() -> None:
    joined, split = date(2006, 4, 3), date(2014, 4, 3)
    link = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=42"
    about = {
        "MAIN": {"category": "Domestic Common Stock Primary Class", "secfilings": link},
        "TWIN": {"category": "Domestic Common Stock Secondary Class", "secfilings": link},
    }
    spells = one_class_each({"MAIN": [(split, None)], "TWIN": [(joined, None)]}, about)
    assert spells == {"MAIN": [(split, None)], "TWIN": [(joined, split)]}


def test_banks_and_insurers_have_no_gross_profit() -> None:
    assert filing(REPORT, "Software").gross_profit == 40
    assert filing({**REPORT, "gp": "100", "cor": "0"}, "Banks - Diversified").gross_profit is None
    assert filing(REPORT, "Insurance - Life").gross_profit is None


def test_a_stock_is_dated_by_when_things_became_public() -> None:
    prices = [{"date": f"2020-05-0{n}", "closeadj": str(n)} for n in (1, 4, 5)]
    caps = [{"date": "2020-05-04", "marketcap": "2.5"}]
    late = {**REPORT, "datekey": "2020-08-01", "reportperiod": "2020-06-30"}
    stock = make_stock("S", prices, caps, [late, REPORT], "", {"S": [(date(2020, 1, 1), None)]})
    assert stock is not None
    assert list(stock.market_cap) == [0, 2_500_000, 2_500_000]
    assert [f.filed for f in stock.filings] == [date(2020, 5, 1), date(2020, 8, 1)]
    assert make_stock("S", [], caps, [], "", {"S": []}) is None


def served(tmp_path: Path, *replies: httpx2.Response) -> tuple[Sharadar, list[httpx2.Request]]:
    script, seen = list(replies), list[httpx2.Request]()

    def answer(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return script.pop(0)

    http = httpx2.Client(transport=httpx2.MockTransport(answer))
    return Sharadar("secret", http, tmp_path), seen


def test_pages_are_joined_and_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sharadar, "PAGE", 2)
    waits: list[float] = []
    monkeypatch.setattr(sharadar.time, "sleep", waits.append)
    source, seen = served(
        tmp_path,
        httpx2.Response(200, json={"data": [{"n": 1}, {"n": 2}]}),
        httpx2.Response(429, headers={"Retry-After": "3"}),
        httpx2.Response(200, json={"data": [{"n": 3}]}),
    )
    assert source.rows("stocks", "S") == [{"n": 1}, {"n": 2}, {"n": 3}]
    assert source.rows("stocks", "S") == [{"n": 1}, {"n": 2}, {"n": 3}]
    assert len(seen) == 3 and waits == [3]
    assert "secret" not in str(seen[0].url)  # the key goes in a header, not the address


def test_a_whole_history_loads(tmp_path: Path) -> None:
    days = [date(1998, 3, 31), date(1998, 4, 30), date(1998, 6, 30)]
    tables: dict[str, list[dict[str, Any]]] = {
        "sp500": CHANGES,
        "tickers": [{"ticker": "OLD", "industry": "Banks - Regional"}],
        "fundamentals": [{**REPORT, "ticker": t, "datekey": "1998-04-01"} for t in ("OLD", "NEW")],
        "daily": [{"date": str(days[0]), "marketcap": "1"}],
        "funds": [{"date": str(d), "closeadj": "100"} for d in days],
    }

    def answer(request: httpx2.Request) -> httpx2.Response:
        table, ticker = request.url.path.rsplit("/", 1)[-1], request.url.params.get("ticker")
        if table != "stocks":
            return httpx2.Response(200, json={"data": tables[table]})
        # DOOMED stops trading, and NEW has no prices at all.
        traded = {"OLD": days, "DOOMED": days[:2], "NEW": []}[str(ticker)]
        prices = [{"date": str(d), "closeadj": "5"} for d in traded]
        return httpx2.Response(200, json={"data": prices})

    http = httpx2.Client(transport=httpx2.MockTransport(answer))
    loaded = Sharadar("secret", http, tmp_path).history()
    assert loaded.without_prices == ["NEW"] and loaded.index_wrong == 0
    assert loaded.market.as_of(days[1]).members() == ["DOOMED", "OLD"]
    assert loaded.market.as_of(days[2]).members() == ["OLD"]
    assert loaded.market.sale_price("DOOMED", days[2]) == (5, True)


@pytest.mark.parametrize(
    "reply",
    [
        httpx2.Response(403),
        httpx2.Response(429, headers={"Retry-After": "7200"}),
        httpx2.Response(200, json={"data": []}, headers={"X-Sharadar-Date-Clamped": "yes"}),
    ],
)
def test_a_short_answer_is_never_kept(tmp_path: Path, reply: httpx2.Response) -> None:
    source, _ = served(tmp_path, reply)
    with pytest.raises(HistoryError):
        source.rows("stocks", "S")
    assert not list(tmp_path.rglob("*.json"))


def test_a_history_with_gaps_is_refused() -> None:
    market = invented_market(stocks=30, years=3)
    start, end = market.days[0], market.days[-1]
    check_covers(History(market, [], 0), start, end)
    with pytest.raises(HistoryError, match="no prices"):
        check_covers(History(market, ["GONE"], 0), start, end)
    with pytest.raises(HistoryError, match="start"):
        check_covers(History(market, [], 0), date(1999, 1, 1), end)
    with pytest.raises(HistoryError, match="stop"):
        check_covers(History(market, [], 0), start, date(2014, 12, 31))


def test_a_run_is_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    market = invented_market(stocks=30, years=3)
    monkeypatch.setitem(PERIODS, "tuning", (market.days[0], market.days[-1]))
    monkeypatch.setattr(command, "share_of_random_beaten", lambda *_: 0.5)
    ledger = Ledger(tmp_path / "runs.jsonl")
    assert "a year" in run_period(History(market, [], 0), "tuning", ledger, "try")
    assert [r["note"] for r in ledger.rows()] == ["try"]


@pytest.mark.parametrize("arguments", [["tuning"], ["test"], ["test", "--spend"]])
def test_real_runs_need_a_key_and_a_decision(
    arguments: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("SHARADAR_API_KEY", raising=False)
    assert command.main(arguments) == 1
    assert capsys.readouterr().err
