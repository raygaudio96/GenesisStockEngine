"""Stop private data and secrets from reaching this public repo.

    python scripts/check_private.py            the files git tracks
    python scripts/check_private.py --history  every version of every file, and every commit

Generic patterns live here. Words that are private themselves can't be listed in a public file,
so they are read from `.private-terms` (ignored by git) or the file in PRIVATE_TERMS_FILE.
A finding never prints what it matched: this output lands in public logs.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

PATTERNS = {
    "a secret key": r"sk[-]ant-|[sp]k-lf-|\bgh[pousr]_\w{20}|github[_]pat_|\bAKIA\w{12}"
    r"|\bAIza[\w-]{20}|-----BEGIN [A-Z ]*PRIVATE KEY",
    "a key with a value": r"(?i)(?:key|token|secret|password)[\"']?\s*[=:]\s*[\"']?"
    r"(?=[\w-]*\d)(?=[\w-]*[a-z])[\w-]{20,}",
    # GitHub signs the merges it makes as noreply@github.com. In code, that can follow a "\\n".
    "an email address": r"(?<![\w.+-])(?!(?:(?<=\\)n)?noreply@github\.com\b)[\w.+-]+@"
    r"(?!example\.com|anthropic\.com|users\.noreply\.github\.com)"
    r"[\w-]+\.[a-z]{2,}\b",
    "the end of an account number": r"(?:\.{3}|\u2026|[xX*]{3,})\s?\d{4}\b",
    "a long number": r"(?<![\w.])\d{9,}(?![\w.])",
    "a path on someone's computer": r"/(?:Users|home)/\w|[A-Z]:\\Users\\",
    "a private link": r"(?:notion\.(?:so|com|site)|claude\.ai|(?:docs|drive)\.google\.com)/\w",
}
COMPILED = {name: re.compile(pattern) for name, pattern in PATTERNS.items()}

#: Market data can't be republished, and exports are where real holdings hide.
BLOCKED_FILES = re.compile(
    r"\.(?:csv|tsv|parquet|xlsx?|db|sqlite3?|pickle|pkl|zip|gz|bundle|pem|key|log|pdf)$"
    r"|(?:^|/)\.env(?!\.example$)|(?:^|/)\.private-terms$",
    re.I,
)
MAX_BYTES = 300_000
#: Hashes and version numbers from the package index, written by uv.
GENERATED = {"uv.lock"}


def private_terms() -> list[re.Pattern[str]]:
    path = Path(os.environ.get("PRIVATE_TERMS_FILE", ".private-terms"))
    if not path.exists():
        return []
    lines = (line.strip() for line in path.read_text().splitlines())
    return [re.compile(rf"(?<!\w){re.escape(t)}(?!\w)", re.I) for t in lines if t and t[0] != "#"]


def problems(name: str, content: bytes, terms: list[re.Pattern[str]]) -> Iterator[str]:
    if BLOCKED_FILES.search(name):
        yield f"{name}: this kind of file doesn't belong here"
        return
    if len(content) > MAX_BYTES and PurePosixPath(name).name not in GENERATED:
        yield f"{name}: larger than {MAX_BYTES:,} bytes"
    if PurePosixPath(name).name in GENERATED:
        return
    text = f"{name}\n{content.decode('utf-8', errors='replace')}"
    for number, line in enumerate(text.splitlines()):
        for what, pattern in COMPILED.items():
            if pattern.search(line):
                yield f"{name}:{number}: {what}"
        if any(term.search(line) for term in terms):
            yield f"{name}:{number}: a private term"


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout


def tracked() -> Iterator[tuple[str, bytes]]:
    for name in git("ls-files", "-z").decode().split("\0"):
        if name and Path(name).is_file():
            yield name, Path(name).read_bytes()


def history() -> Iterator[tuple[str, bytes]]:
    seen = set()
    for commit in git("rev-list", "--all").decode().split():
        yield f"commit {commit[:8]}", git("show", "-s", "--format=%an%n%ae%n%cn%n%ce%n%B", commit)
        for entry in git("ls-tree", "-rz", commit).decode().split("\0"):
            if not entry:
                continue
            meta, name = entry.split("\t", 1)
            blob = meta.split()[2]
            if (name, blob) not in seen:
                seen.add((name, blob))
                yield name, git("cat-file", "blob", blob)


def main() -> int:
    terms = private_terms()
    sources = history() if "--history" in sys.argv[1:] else tracked()
    checked, found = 0, list[str]()
    for name, content in sources:
        checked += 1
        found += problems(name, content, terms)
    print("\n".join(found) or f"Clean: {checked} items, {len(terms)} private terms.")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
