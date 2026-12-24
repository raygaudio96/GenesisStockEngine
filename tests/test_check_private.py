from __future__ import annotations

import re

import pytest

from scripts.check_private import problems


@pytest.mark.parametrize(
    "line",
    [
        "sk-" + "ant-api03-abc",
        "API_KEY=" + "a1b2c3d4" * 4,
        "someone" + "@gmail.com",
        "someone" + "@github.com",
        "not-noreply" + "@github.com",
        "nnoreply" + "@github.com",
        "Checking (.." + ".1234)",
        "/Us" + "ers/someone/file",
        "https://app.notion" + ".com/p/abc",
        "account 1234" + "56789",
    ],
)
def test_private_things_are_caught_and_not_repeated(line: str) -> None:
    found = list(problems("notes.md", line.encode(), []))
    assert found and all(line not in f for f in found)


@pytest.mark.parametrize("name", ["holdings.csv", ".env", "a/.env.local", "data/prices.parquet"])
def test_blocked_files(name: str) -> None:
    assert list(problems(name, b"", []))


def test_private_terms() -> None:
    terms = [re.compile(r"(?<!\w)zebra(?!\w)", re.I)]
    assert list(problems("a.md", b"The Zebra account", terms)) == ["a.md:1: a private term"]


def test_ordinary_text_passes() -> None:
    text = b"KEY = os.environ['ENGINE_API_KEY']\n$100,000 and 1e9\n"
    text += b"noreply@anthropic.com\nnoreply@github.com\n"
    assert list(problems("a.py", text, [])) == []
