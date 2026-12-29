"""Optional read-only SQLite FTS5 title retrieval for brand and model terms."""

import re
import sqlite3
from contextlib import closing
from pathlib import Path

DEFAULT_INDEX = Path(__file__).resolve().parents[1] / "Data(amazan)/features/titles.sqlite"


def search_titles(path: Path, query: str, limit: int, *, phrase: bool = False) -> list[str]:
    # Users supply words, never raw FTS operators or SQL expressions.
    words = re.findall(r"[^\W_]+", query.casefold())
    tokens = words[:32] if phrase else list(dict.fromkeys(words))[:12]
    if not tokens:
        return []
    match = " AND ".join(f'"{word}"' for word in tokens)
    if phrase:
        match = '"' + " ".join(tokens) + '"'
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return [
            row[0]
            for row in db.execute(
                "SELECT asin FROM titles WHERE titles MATCH ? ORDER BY rank, rowid LIMIT ?",
                (match, limit),
            )
        ]


def title_match(query: str, title: str) -> int:
    """3 for a complete title, 2 for a prefix, 1 for an interior token phrase."""
    needle = re.findall(r"[^\W_]+", query.casefold())
    words = re.findall(r"[^\W_]+", title.casefold())
    if not needle:
        return 0
    if needle == words:
        return 3
    if words[: len(needle)] == needle:
        return 2
    return int((" " + " ".join(needle) + " ") in (" " + " ".join(words) + " "))
