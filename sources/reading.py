"""What a research note reads: the risks from the annual report, and the latest results."""

from __future__ import annotations

from engine.notes import Section
from sources.sec import Report, Sec, results_discussion, risk_factors


def sections_for(sec: Sec, cik: int) -> tuple[list[Section], list[str]]:
    """The sections found, newest report first, and the names of any that weren't.

    Risks come from the 10-K because a 10-Q usually only lists what changed.
    """
    newest, annual = sec.latest(cik), sec.latest(cik, ("10-K",))
    newest_text = sec.text(newest)
    annual_text = newest_text if annual == newest else sec.text(annual)
    wanted = [
        ("Results", newest, results_discussion(newest_text, newest.form)),
        ("Risk factors", annual, risk_factors(annual_text)),
    ]
    found = [_section(title, report, text) for title, report, text in wanted if text]
    return found, [f"{title} ({report.form})" for title, report, text in wanted if not text]


def _section(title: str, r: Report, text: str) -> Section:
    return Section(title, r.form, r.filed, r.accession, r.url, text)
