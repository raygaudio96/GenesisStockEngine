"""Rate limits for the public demo, so strangers can't run up the bill.

Counts live in Redis when it is configured. Without it they live in memory, which is fine on
one machine. On serverless each instance would keep its own count, so there the demo refuses.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from dataclasses import dataclass
from typing import Protocol

import httpx2


class CounterUnavailable(Exception):
    """The counter can't be reached. Callers must refuse, since the limit can't be checked."""


class Counter(Protocol):
    def add(self, key: str, ttl_seconds: int) -> int:
        """Add one and return the new count."""
        ...


class MemoryCounter:
    def __init__(self) -> None:
        self._counts: dict[str, tuple[int, float]] = {}
        self._lock = threading.Lock()

    def add(self, key: str, ttl_seconds: int) -> int:
        now = time.time()
        with self._lock:
            self._counts = {k: v for k, v in self._counts.items() if v[1] > now}
            count, expires = self._counts.get(key, (0, now + ttl_seconds))
            self._counts[key] = (count + 1, expires)
            return count + 1


class NoCounter:
    def add(self, key: str, ttl_seconds: int) -> int:
        raise CounterUnavailable("no shared counter is set up")


class RedisCounter:
    """Upstash Redis over its REST API."""

    def __init__(self, url: str, token: str) -> None:
        self._url = url.rstrip("/") + "/pipeline"
        self._headers = {"Authorization": f"Bearer {token}"}

    def add(self, key: str, ttl_seconds: int) -> int:
        commands = [["INCR", key], ["EXPIRE", key, str(ttl_seconds)]]
        try:
            reply = httpx2.post(self._url, headers=self._headers, json=commands, timeout=3)
            reply.raise_for_status()
            return int(reply.json()[0]["result"])
        except (httpx2.HTTPError, LookupError, TypeError, ValueError) as error:
            raise CounterUnavailable(type(error).__name__) from error


@dataclass(frozen=True)
class DemoLimiter:
    counter: Counter
    per_visitor_hourly: int = 10
    everyone_daily: int = 40

    def refusal(self, visitor: str) -> str | None:
        """Why this visitor must wait, or None to go ahead. Counts the attempt."""
        now = int(time.time())
        # Only a hash of the address is kept, and only for the hour.
        who = hashlib.sha256(f"{now // 3600}:{visitor}".encode()).hexdigest()[:24]
        if self.counter.add(f"demo:visitor:{who}", 3600) > self.per_visitor_hourly:
            return "You've reached the demo's hourly limit. Try again in an hour."
        if self.counter.add(f"demo:day:{now // 86400}", 86400) > self.everyone_daily:
            return "The demo has reached its limit for today. Try again tomorrow."
        return None


def counter_from_env() -> Counter:
    url = os.environ.get("UPSTASH_REDIS_REST_URL")
    token = os.environ.get("UPSTASH_REDIS_REST_TOKEN")
    if url and token:
        return RedisCounter(url, token)
    # On Vercel a count in memory limits nothing, so the demo stays shut until Redis is set up.
    return NoCounter() if os.environ.get("VERCEL") else MemoryCounter()
