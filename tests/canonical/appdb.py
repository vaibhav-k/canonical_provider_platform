"""The app database in SQLite, with the tables and columns of ``serving.sql``."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

_SQL = Path(__file__).resolve().parents[2] / "fabric" / "sql" / "serving.sql"
_TABLE = re.compile(r"CREATE TABLE app\.(\w+) \(\n(.*?)\n\);", re.DOTALL)
_DEFAULTS = {
    ("job", "status"): " DEFAULT 'queued'",
    ("decision", "kind"): " DEFAULT 'match'",
    ("decision", "chosen_id"): " DEFAULT ''",
    ("decision", "note"): " DEFAULT ''",
    ("decision", "decided_at"): " DEFAULT CURRENT_TIMESTAMP",
    ("job", "created_at"): " DEFAULT CURRENT_TIMESTAMP",
    ("upload", "created_at"): " DEFAULT CURRENT_TIMESTAMP",
}


def schema() -> dict[str, tuple[list[str], str]]:
    """Table name to its columns and its primary key, as ``serving.sql`` has them."""
    tables: dict[str, tuple[list[str], str]] = {}
    for name, body in _TABLE.findall(_SQL.read_text(encoding="utf-8")):
        columns = re.findall(r"^    ([a-z_]+) ", body, re.MULTILINE)
        key = re.findall(r"PRIMARY KEY \(([^)]*)\)", body)[0]
        tables[name] = (columns, key)
    return tables


def database() -> sqlite3.Connection:
    """An empty app database."""
    connection = sqlite3.connect(":memory:")
    connection.execute("ATTACH DATABASE ':memory:' AS app")
    for name, (columns, key) in schema().items():
        parts = [c + _DEFAULTS.get((name, c), "") for c in columns]
        parts.append(f"PRIMARY KEY ({key})")
        connection.execute(f"CREATE TABLE app.{name} ({', '.join(parts)})")
    connection.commit()
    return connection
