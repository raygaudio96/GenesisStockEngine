from __future__ import annotations

from collections.abc import Iterator
from datetime import date
from pathlib import Path

import anthropic
import pytest
from conftest import ScriptedClient, reply
from fastapi.testclient import TestClient
from test_paper import note

from engine.agent import Agent
from engine.api import app, get_agent, get_limiter, get_researcher, get_sec
from engine.config import ModelSettings
from engine.limiter import CounterUnavailable, DemoLimiter, MemoryCounter, counter_from_env
from engine.notes import Researcher, save_note
from engine.sample import sample_portfolio
from engine.stocks import Snapshot, save_snapshot
from research.invented import invented_snapshot
from sources.sec import Report

KEY = "k" * 40
BODY = {"question": "Can I buy more FERN?", "portfolio": sample_portfolio().model_dump(mode="json")}


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("ENGINE_API_KEY", KEY)
    script = [reply("clarify", "none", "How much?")] * 5
    app.dependency_overrides[get_agent] = lambda: Agent(ScriptedClient(*script), ModelSettings())
    limiter = DemoLimiter(MemoryCounter(), per_visitor_hourly=2, everyone_daily=3)
    app.dependency_overrides[get_limiter] = lambda: limiter
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_ask_with_the_key(client: TestClient) -> None:
    reply = client.post("/v1/ask", json=BODY, headers={"Authorization": f"Bearer {KEY}"})
    assert reply.status_code == 200
    assert reply.json()["kind"] == "clarify"


@pytest.mark.parametrize("header", ["", "Bearer ", "Bearer wrong", KEY])
def test_ask_without_the_key(client: TestClient, header: str) -> None:
    assert client.post("/v1/ask", json=BODY, headers={"Authorization": header}).status_code == 401


@pytest.mark.parametrize("key", ["", "short"])
def test_a_missing_or_weak_key_closes_the_endpoint(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    monkeypatch.setenv("ENGINE_API_KEY", key)
    reply = client.post("/v1/ask", json=BODY, headers={"Authorization": f"Bearer {key}"})
    assert reply.status_code == 503


def test_errors_do_not_repeat_the_portfolio(client: TestClient) -> None:
    bad = BODY | {"portfolio": {"as_of": "2027-01-04", "holdings": -98765}}
    reply = client.post("/v1/ask", json=bad, headers={"Authorization": f"Bearer {KEY}"})
    assert reply.status_code == 422
    assert "98765" not in reply.text


def test_demo_limits(client: TestClient) -> None:
    def ask(ip: str) -> int:
        body = {"question": "Can I buy more FERN?"}
        return client.post("/demo/ask", json=body, headers={"x-real-ip": ip}).status_code

    assert [ask("1.1.1.1") for _ in range(3)] == [200, 200, 429]
    assert [ask("2.2.2.2"), ask("3.3.3.3")] == [200, 429]  # the daily limit


def test_demo_closes_when_it_cannot_count(client: TestClient) -> None:
    class Down:
        def add(self, key: str, ttl_seconds: int) -> int:
            raise CounterUnavailable("down")

    app.dependency_overrides[get_limiter] = lambda: DemoLimiter(Down())
    assert client.post("/demo/ask", json={"question": "Can I buy more FERN?"}).status_code == 503


def test_on_vercel_the_demo_needs_a_shared_counter(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("UPSTASH_REDIS_REST_URL", raising=False)
    app.dependency_overrides[get_limiter] = lambda: DemoLimiter(counter_from_env())
    assert client.post("/demo/ask", json={"question": "Can I buy FERN?"}).status_code == 503


def test_demo_refuses_a_portfolio(client: TestClient) -> None:
    assert client.post("/demo/ask", json=BODY).status_code == 422


def test_pages(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/demo/portfolio").json()["holdings"]
    assert "text/html" in client.get("/").headers["content-type"]


# -- stocks --------------------------------------------------------------------------------

AUTH = {"Authorization": f"Bearer {KEY}"}


class FilingsOnHand:
    def __init__(self, accession: str) -> None:
        self.report = Report("10-Q", date(2026, 11, 3), accession, "https://example.com")

    def latest(self, cik: int, forms: tuple[str, ...] = ()) -> Report:
        return self.report


@pytest.fixture
def ranked(client: TestClient) -> Snapshot:
    snapshot = invented_snapshot(date(2027, 1, 4))
    save_snapshot(snapshot)
    return snapshot


@pytest.mark.parametrize("path", ["/v1/stocks", "/v1/stocks/S053", "/v1/paper"])
def test_stock_data_needs_the_key(client: TestClient, ranked: Snapshot, path: str) -> None:
    # Prices behind it are licensed for private use, so none of it may be public.
    assert client.get(path).status_code == 401
    assert client.post("/v1/stocks/S053/note").status_code == 401


def test_the_ranking(client: TestClient, ranked: Snapshot) -> None:
    body = client.get("/v1/stocks?limit=3", headers=AUTH).json()
    assert [r["rank"] for r in body["rows"]] == [1, 2, 3]
    assert "recommendation" in Snapshot.model_fields["notice"].default


def test_one_stock(client: TestClient, ranked: Snapshot) -> None:
    ticker = ranked.rows[4].ticker
    body = client.get(f"/v1/stocks/{ticker.lower()}", headers=AUTH).json()
    assert body["stock"]["rank"] == 5 and body["note"] is None
    assert client.get("/v1/stocks/NOPE", headers=AUTH).status_code == 404


def test_before_any_ranking(client: TestClient) -> None:
    assert client.get("/v1/stocks", headers=AUTH).status_code == 404
    assert client.get("/v1/paper", headers=AUTH).status_code == 404


def test_a_saved_note_is_not_paid_for_twice(client: TestClient, ranked: Snapshot) -> None:
    ticker = ranked.rows[0].ticker
    save_note(note(ticker))
    model = ScriptedClient()
    app.dependency_overrides[get_researcher] = lambda: Researcher(model, ModelSettings())  # type: ignore[arg-type]
    app.dependency_overrides[get_sec] = lambda: FilingsOnHand("A")
    reply = client.post(f"/v1/stocks/{ticker}/note", headers=AUTH)
    assert reply.status_code == 200 and reply.json()["ticker"] == ticker
    assert model.requests == []


def test_the_demo_ranking_is_open_and_invented(client: TestClient, ranked: Snapshot) -> None:
    body = client.get("/demo/stocks").json()
    assert body["source"] == "invented"


def test_no_credentials_is_not_a_crash(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    real = Agent(anthropic.Anthropic(max_retries=0), ModelSettings())
    app.dependency_overrides[get_agent] = lambda: real
    body = client.post("/demo/ask", json={"question": "Can I buy more FERN?"}).json()
    assert body["source"] == "fallback" and "invested" in body["explanation"]
