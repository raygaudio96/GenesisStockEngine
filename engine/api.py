"""The HTTP API.

Needs the API key:
POST /v1/ask                    a question and a portfolio
GET  /v1/stocks                 the ranking, best first
GET  /v1/stocks/{ticker}        one stock, with its research note if there is one
POST /v1/stocks/{ticker}/note   write a research note from its latest filings; costs money
GET  /v1/paper                  how the paper portfolios are doing

No key, invented data only:
POST /demo/ask                  a question about the made-up portfolio; rate limited
GET  /demo/portfolio
GET  /demo/stocks
GET  /healthz
GET  /              the demo page
"""

from __future__ import annotations

import hmac
import logging
import os
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Annotated
from zoneinfo import ZoneInfo

import anthropic
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from engine import NAME
from engine.agent import Agent, Answer
from engine.config import ModelSettings
from engine.limiter import CounterUnavailable, DemoLimiter, counter_from_env
from engine.notes import Note, NoteError, Researcher, load_note, save_note
from engine.portfolio import Portfolio
from engine.sample import sample_portfolio
from engine.stocks import PaperReport, Snapshot, StockRow, load_paper, load_snapshot
from engine.tools import Stocks
from engine.trace import Trace, langfuse_from_env
from research.invented import invented_snapshot
from sources.reading import sections_for
from sources.sec import Sec, SecError

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
log = logging.getLogger("engine.api")

DEMO_PAGE = Path(__file__).parent / "static" / "index.html"
DEMO_TIMEZONE = ZoneInfo("America/New_York")
MIN_KEY_LENGTH = 32

Question = Annotated[str, Field(min_length=3, max_length=500)]


class DemoRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Question


class AskRequest(DemoRequest):
    portfolio: Portfolio


class StockDetail(BaseModel):
    prices_as_of: date
    notice: str
    ranked: int
    stock: StockRow
    note: Note | None


app = FastAPI(title=NAME, version="0.1.0", description=__doc__)


@lru_cache
def get_agent() -> Agent:
    return Agent(anthropic.Anthropic(max_retries=2), ModelSettings.from_env())


@lru_cache
def get_researcher() -> Researcher:
    return Researcher(anthropic.Anthropic(max_retries=2), ModelSettings.from_env())


@lru_cache
def get_sec() -> Sec:
    return Sec()


@lru_cache(maxsize=2)
def demo_snapshot(today: date) -> Snapshot:
    return invented_snapshot(today)


@lru_cache
def get_limiter() -> DemoLimiter:
    return DemoLimiter(counter_from_env())


get_langfuse = lru_cache(langfuse_from_env)


def require_key(authorization: Annotated[str, Header()] = "") -> None:
    expected = os.environ.get("ENGINE_API_KEY", "")
    if len(expected) < MIN_KEY_LENGTH:
        # Closed by default: a missing or weak key must not open the endpoint.
        log.error("ENGINE_API_KEY is missing or shorter than %d characters", MIN_KEY_LENGTH)
        raise HTTPException(503, "This endpoint isn't set up yet.")
    if not hmac.compare_digest(authorization.encode(), f"Bearer {expected}".encode()):
        raise HTTPException(401, "Missing or wrong API key.")


def limit_demo(request: Request, limiter: Annotated[DemoLimiter, Depends(get_limiter)]) -> None:
    # Vercel sets x-real-ip itself, so a visitor can't choose it there.
    fallback = request.client.host if request.client else "unknown"
    try:
        refusal = limiter.refusal(request.headers.get("x-real-ip", fallback))
    except CounterUnavailable as error:
        log.error("rate limit counter unavailable: %s", error)
        raise HTTPException(503, "The demo is unavailable right now.") from error
    if refusal:
        raise HTTPException(429, refusal)


@app.exception_handler(RequestValidationError)
async def _invalid(_: Request, error: RequestValidationError) -> JSONResponse:
    # FastAPI's default repeats the input back. A portfolio shouldn't end up in someone's logs.
    detail = [{"loc": e["loc"], "msg": e["msg"]} for e in error.errors()]
    return JSONResponse({"detail": detail}, status_code=422)


@app.post("/v1/ask", dependencies=[Depends(require_key)])
def ask(body: AskRequest, agent: Annotated[Agent, Depends(get_agent)]) -> Answer:
    trace = Trace(record_content=False, langfuse=get_langfuse())
    return agent.ask(body.question, body.portfolio, trace, Stocks(load_snapshot(), load_note))


def live_ranking() -> Snapshot:
    snapshot = load_snapshot()
    if snapshot is None:
        raise HTTPException(404, "No ranking has been made yet.")
    return snapshot


Ranking = Annotated[Snapshot, Depends(live_ranking)]


def _stock(snapshot: Snapshot, ticker: str) -> StockRow:
    row = snapshot.find(ticker)
    if row is None:
        raise HTTPException(404, "That ticker isn't ranked.")
    return row


@app.get("/v1/stocks", dependencies=[Depends(require_key)])
def stocks(ranking: Ranking, limit: Annotated[int, Query(ge=1, le=500)] = 50) -> Snapshot:
    return ranking.model_copy(update={"rows": ranking.rows[:limit]})


@app.get("/v1/stocks/{ticker}", dependencies=[Depends(require_key)])
def stock(ticker: str, ranking: Ranking) -> StockDetail:
    row = _stock(ranking, ticker)
    return StockDetail(
        prices_as_of=ranking.as_of,
        notice=ranking.notice,
        ranked=len(ranking.rows),
        stock=row,
        note=load_note(row.ticker),
    )


@app.post("/v1/stocks/{ticker}/note", dependencies=[Depends(require_key)])
def write_note(
    ticker: str,
    ranking: Ranking,
    researcher: Annotated[Researcher, Depends(get_researcher)],
    sec: Annotated[Sec, Depends(get_sec)],
) -> Note:
    row = _stock(ranking, ticker)
    try:
        saved = load_note(row.ticker)
        if saved is not None and sec.latest(row.cik).accession in saved.reports:
            return saved  # nothing new to read, so nothing to pay for
        sections, not_read = sections_for(sec, row.cik)
        note = researcher.write(row.ticker, row.name, sections, not_read)
    except (NoteError, SecError) as error:
        raise HTTPException(502, f"No note was written: {error}.") from error
    save_note(note)
    return note


@app.get("/v1/paper", dependencies=[Depends(require_key)])
def paper() -> PaperReport:
    report = load_paper()
    if report is None:
        raise HTTPException(404, "The paper portfolios haven't been valued yet.")
    return report


@app.post("/demo/ask", dependencies=[Depends(limit_demo)])
def demo_ask(body: DemoRequest, agent: Annotated[Agent, Depends(get_agent)]) -> Answer:
    trace = Trace(record_content=True, langfuse=get_langfuse())
    return agent.ask(body.question, demo_portfolio(), trace, Stocks(demo_stocks()))


@app.get("/demo/portfolio")
def demo_portfolio() -> Portfolio:
    return sample_portfolio(datetime.now(DEMO_TIMEZONE).date())


@app.get("/demo/stocks")
def demo_stocks() -> Snapshot:
    return demo_snapshot(datetime.now(DEMO_TIMEZONE).date())


@app.get("/healthz")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def demo_page() -> FileResponse:
    return FileResponse(DEMO_PAGE)
