"""
The tables the app reads, made from a run, and how they are written to its database.

``fabric/sql/serving.sql`` holds the same tables and columns. The database is reached
through any DB-API cursor that takes ``?`` parameters, so no driver is needed here.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import pandas as pd

from ..stress import as_dicts, rows_to_frame
from .lake import DETAIL_COLUMNS, SEARCH_COLUMNS, active_sites
from .pipeline import Run

Row = dict[str, str]

_TABLES: dict[str, list[str]] = {
    "provider_site": [*SEARCH_COLUMNS, "location_id"],
    "fact": ["provider_id", "fact_no", "site", *DETAIL_COLUMNS],
    "review_item": [
        "item_id",
        "npi",
        "name",
        "address",
        "city",
        "state",
        "phone",
        "specialty",
        "source_system",
        "reason",
        "candidates",
    ],
    "source_record": [
        "record_id",
        "name",
        "address",
        "city",
        "state",
        "source_system",
        "source_date",
        "details",
    ],
}

# What an upload can change that has no column of its own in ``source_record``.
_DETAILS = (
    "quality_tier",
    "npi",
    "credential",
    "specialty",
    "suite",
    "zip",
    "phone",
    "hours",
    "accepting_new_patients",
)


class Cursor(Protocol):
    """The calls of a DB-API cursor used to write and read the app database."""

    @property
    def rowcount(self) -> int:
        """Rows the last statement changed."""
        ...

    def execute(self, sql: str, parameters: Sequence[Any] = (), /) -> object:
        """Run one statement."""
        ...

    def executemany(self, sql: str, rows: Sequence[Sequence[Any]], /) -> object:
        """Run one statement once for every row."""
        ...

    def fetchall(self) -> list[Any]:
        """The rows the last statement found."""
        ...


def _facts(run: Run) -> list[Row]:
    """Every value held, numbered within its provider."""
    places = {
        r["location_id"]: ", ".join(r[c] for c in ("address", "city", "state", "zip"))
        for r in as_dicts(run.canonical.location)[1]
    }
    numbers: Counter[str] = Counter()
    rows: list[Row] = []
    for row in as_dicts(run.canonical.lineage)[1]:
        provider, _, location = row["entity_id"].partition("|")
        numbers[provider] += 1
        if row["field"] == "location":
            row["value"] = places.get(row["value"], row["value"])
        rows.append(
            {c: row[c] for c in DETAIL_COLUMNS}
            | {
                "provider_id": provider,
                "fact_no": str(numbers[provider]),
                "site": places.get(location, location),
            }
        )
    return rows


def _candidate(provider: Row) -> dict[str, object]:
    return {
        "npi": provider["npi"],
        "name": f"{provider['first_name']} {provider['last_name']}".strip(),
        "address": ", ".join(
            provider.get(c, "")
            for c in ("practice_address", "city", "state", "zip")
            if provider.get(c, "")
        ),
        "phone": provider.get("phone", ""),
        "specialty": provider.get("specialty", ""),
        "deactivated": provider.get("status") == "deactivated",
    }


def _name(record: Row) -> str:
    """A record's name, from the parts it has."""
    parts = ("first_name", "middle_name", "last_name", "suffix")
    return " ".join(record[c] for c in parts if record[c])


def _source_records(run: Run) -> list[Row]:
    """Every record held, so an upload can say which ones it would replace."""
    kept = ("record_id", "address", "city", "state", "source_system", "source_date")
    return [
        {c: record[c] for c in kept}
        | {
            "name": _name(record),
            "details": json.dumps({c: record[c] for c in _DETAILS if record.get(c)}),
        }
        for record in as_dicts(run.inputs.records)[1]
    ]


def _evidence(match: Row, npi: str) -> dict[str, object]:
    """What the rules and the model made of one candidate."""
    scores = dict(p.split(":") for p in match["candidate_scores"].split(";") if p)
    evidence: dict[str, object] = {}
    if npi in scores:
        evidence["score"] = float(scores[npi])
    if npi == match["leaning"]:
        evidence["ai"] = match["confidence"]
    return evidence


def _review_items(run: Run, registry: pd.DataFrame) -> list[Row]:
    """The records in no provider yet, with the NPPES providers suggested for them."""
    matches = {r["record_id"]: r for r in as_dicts(run.matches)[1]}
    records = {r["record_id"]: r for r in as_dicts(run.inputs.records)[1]}
    known = {r["npi"]: r for r in as_dicts(registry)[1]}
    rows: list[Row] = []
    for waiting in as_dicts(run.exceptions)[1]:
        record = records[waiting["record_id"]]
        match = matches[waiting["record_id"]]
        numbers = match["candidates"].split(";")
        rows.append(
            {
                c: record[c]
                for c in (
                    "npi",
                    "address",
                    "city",
                    "state",
                    "phone",
                    "specialty",
                    "source_system",
                )
            }
            | {
                "item_id": record["record_id"],
                "name": _name(record),
                "reason": waiting["reason"],
                "candidates": json.dumps(
                    [
                        _candidate(known[n]) | _evidence(match, n)
                        for n in numbers
                        if n in known
                    ]
                ),
            }
        )
    return rows


def serving_tables(run: Run, registry: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    The app's four tables.

    Args:
        run: The run to show.
        registry: The NPPES rows the run matched against.
    """
    rows = {
        "provider_site": active_sites(run),
        "fact": _facts(run),
        "review_item": _review_items(run, registry),
        "source_record": _source_records(run),
    }
    return {
        name: rows_to_frame(columns, rows[name]) for name, columns in _TABLES.items()
    }


def publish(cursor: Cursor, tables: Mapping[str, pd.DataFrame]) -> None:
    """
    Replace the app's tables. The caller commits, or rolls back.

    Table and column names come only from this module; values are always parameters.
    """
    for name, columns in _TABLES.items():
        cursor.execute(f"DELETE FROM app.{name}")  # noqa: S608
        rows = [tuple(row[c] for c in columns) for row in as_dicts(tables[name])[1]]
        if rows:
            marks = ", ".join("?" * len(columns))
            cursor.executemany(
                f"INSERT INTO app.{name} ({', '.join(columns)}) VALUES ({marks})",  # noqa: S608
                rows,
            )
