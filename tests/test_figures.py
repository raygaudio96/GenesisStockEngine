from __future__ import annotations

import pytest

from engine.figures import unsupported

SOURCES = [
    '{"amount": "$2,500", "low": "-$450", "cents": "$4,216.80", "pct": "25.2%", '
    '"on": "March 1, 2027", "fits": "July 10, 2027"}',
    "Can I spend 3000 on a trip in May?",
]


@pytest.mark.parametrize(
    "text",
    [
        "You asked about $2,500 on March 1, 2027.",
        "It fits from July 10.",
        "It fits from July 10th, and saves 25.2%.",
        "That is $2.5k.",
        "About 2,500 dollars in March 2027.",
        "Cash gets to $4,217 or $4,216.80.",
        "Cash would hit -$450.",
        "The $3,000 you mentioned is too much for May.",
        "Over the next 12 months there are 2 options.",
        "No figures at all.",
    ],
)
def test_supported(text: str) -> None:
    assert unsupported(text, SOURCES) == []


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("You would have $2,600.", ["$2,600"]),
        ("Cash would be $450.", ["$450"]),  # the tool said minus $450
        ("You'd save 25%.", []),  # the same figure in whole units
        ("You'd save 26%.", ["26%"]),
        ("That's $25 a day.", ["$25"]),  # 25.2% doesn't vouch for $25
        ("It fits from July 11.", ["July 11"]),
        ("It fits from July 10, 2028.", ["July 10, 2028"]),
        ("It fits from 2027-07-11.", ["2027-07-11"]),
        ("It fits from 7/11/2027.", ["7/11/2027"]),
        ("It fits on 11 July.", ["11 July"]),
        ("You asked about May 3.", ["May 3"]),  # the question only said May
        ("Try August 2027.", ["August 2027"]),
        ("You have 1850 left.", ["1850"]),
        ("That leaves two thousand dollars.", ["two thousand dollars"]),
        ("Around $2.6k.", ["$2.6k"]),
    ],
)
def test_unsupported(text: str, found: list[str]) -> None:
    assert unsupported(text, SOURCES) == found
