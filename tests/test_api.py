from __future__ import annotations

from collections.abc import Iterator

import pytest
from conftest import ScriptedClient, reply
from fastapi.testclient import TestClient

from engine.agent import Agent
from engine.api import app, get_agent, get_limiter
from engine.config import ModelSettings
from engine.limiter import CounterUnavailable, DemoLimiter, MemoryCounter, counter_from_env
from engine.sample import sample_portfolio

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
