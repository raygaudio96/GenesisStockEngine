"""Daily closing prices from Massive, for a private ranking.

A personal plan's prices can't be shown publicly, so nothing made from them is committed or
served without the API key. Closes are adjusted for splits but not dividends.
"""

from __future__ import annotations

import os
import time
from datetime import UTC, date, datetime, timedelta
from typing import Any

import httpx2

BASE = "https://api.massive.com"
#: The free plan allows five calls a minute.
WAIT_SECONDS = 15
TRIES = 6
CLOCK = "SPY"


class PriceError(Exception):
    pass


class Prices:
    def __init__(self, key: str | None = None, http: httpx2.Client | None = None) -> None:
        key = key or os.environ.get("MASSIVE_API_KEY", "")
        if not key:
            raise PriceError("MASSIVE_API_KEY isn't set")
        self._headers = {"Authorization": f"Bearer {key}"}
        self._http = http or httpx2.Client(timeout=40)

    def _get(self, path: str, **params: str | int) -> list[dict[str, Any]]:
        for _ in range(TRIES):
            try:
                reply = self._http.get(BASE + path, params=params, headers=self._headers)
            except httpx2.HTTPError as error:
                raise PriceError(type(error).__name__) from error
            if reply.status_code == 429:
                time.sleep(WAIT_SECONDS)
                continue
            if reply.status_code != 200:
                raise PriceError(f"prices answered with status {reply.status_code}")
            rows: list[dict[str, Any]] = reply.json().get("results") or []
            return rows
        raise PriceError("still over the price limit after waiting")

    def trading_days(self, today: date, since: date | None = None) -> list[date]:
        """Every finished trading day since then, or in the past 400 days, oldest first."""
        start = since or today - timedelta(days=400)
        path = f"/v2/aggs/ticker/{CLOCK}/range/1/day/{start}/{today}"
        rows = self._get(path, adjusted="true", limit=50_000)
        return [datetime.fromtimestamp(r["t"] / 1000, UTC).date() for r in rows]

    def closes(self, day: date) -> dict[str, float]:
        return self._market(day, "c")

    def opens(self, day: date) -> dict[str, float]:
        return self._market(day, "o")

    def _market(self, day: date, field: str) -> dict[str, float]:
        path = f"/v2/aggs/grouped/locale/us/market/stocks/{day}"
        return {r["T"]: float(r[field]) for r in self._get(path, adjusted="true")}

    def splits(self, since: date, until: date) -> dict[str, list[tuple[date, float]]]:
        """New shares for each old one, by ticker and day."""
        params: dict[str, str | int] = {
            "execution_date.gte": str(since),
            "execution_date.lte": str(until),
            "limit": 1000,
        }
        found: dict[str, list[tuple[date, float]]] = {}
        for r in self._get("/v3/reference/splits", **params):
            day = date.fromisoformat(r["execution_date"])
            found.setdefault(r["ticker"], []).append((day, r["split_to"] / r["split_from"]))
        return found
