"""
One job of the app: take in uploads and decisions, rerun, and publish the results.

The notebook ``05_app_job`` calls ``run_next_job``. Everything a user typed is checked
first, because one bad row would otherwise stop this job and every job after it.
"""

from __future__ import annotations

import json
import re
import struct
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import pandas as pd

from ..llm import LLMClient
from ..pipeline import read_csv
from ..settings import AdjudicatorSettings
from ..stress import as_dicts, rows_to_frame
from .decisions import DECISION_COLUMNS, validate_decision
from .lake import run_folder
from .pipeline import Run
from .serving import Cursor, publish, serving_tables
from .slice import RECORD_COLUMNS
from .store import load_run

Row = dict[str, str]

_REQUIRED = (
    "record_id",
    "source_system",
    "last_name",
    "address",
    "city",
    "state",
    "source_date",
)
# The widths of the app database, which a longer value would overflow.
_LONGEST = 200
# Ids and the parts of a name: the app joins up to four of the latter into one column.
_SHORT = 100
_SHORT_COLUMNS = ("record_id", "first_name", "middle_name", "last_name", "suffix")
_LONGEST_MESSAGE = 400
_NPI = re.compile(r"[0-9]{10}")
_ZIP = re.compile(r"[0-9]{5}(-?[0-9]{4})?")
_STATE = re.compile(r"[A-Za-z]{2}")
_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
# The attribute the SQL Server ODBC driver reads an access token from.
_ACCESS_TOKEN = 1256


class Connection(Protocol):
    """A DB-API connection with autocommit off."""

    def cursor(self) -> Cursor:
        """A new cursor."""
        ...

    def commit(self) -> None:
        """Keep the changes."""
        ...

    def rollback(self) -> None:
        """Drop the changes."""
        ...


@dataclass
class _Pending:
    """What the users have sent since the last run."""

    records: dict[str, Row] = field(default_factory=dict[str, Row])
    uploads: list[str] = field(default_factory=list[str])
    refused_rows: list[tuple[str, int, str]] = field(
        default_factory=list[tuple[str, int, str]]
    )
    decisions: pd.DataFrame = field(
        default_factory=lambda: rows_to_frame(list(DECISION_COLUMNS), [])
    )
    refused: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])


def token_attributes(token: str) -> dict[int, bytes]:
    """``attrs_before`` for ``pyodbc.connect`` to sign in with an access token."""
    encoded = token.encode("utf-16-le")
    return {_ACCESS_TOKEN: struct.pack("<I", len(encoded)) + encoded}


def _text(row: Mapping[str, object]) -> Row:
    """Keys and values as trimmed text, without a byte-order mark; None is empty."""
    return {
        str(k).lstrip("\ufeff").strip(): "" if v is None else str(v).strip()
        for k, v in row.items()
    }


def _is_day(text: str) -> bool:
    if not _DAY.fullmatch(text):
        return False
    try:
        date.fromisoformat(text)
    except ValueError:
        return False
    return True


def _problem(row: Row, today: date) -> str:
    """Why an uploaded record cannot be taken, or an empty string."""
    for name in _REQUIRED:
        if not row[name]:
            return f"{name} is missing"
    for name in RECORD_COLUMNS:
        longest = _SHORT if name in _SHORT_COLUMNS else _LONGEST
        if len(row[name]) > longest:
            return f"{name} is too long"
    if row["npi"] and not _NPI.fullmatch(row["npi"]):
        return "npi must be 10 digits"
    if row["zip"] and not _ZIP.fullmatch(row["zip"]):
        return "zip must be 5 or 9 digits"
    if not _STATE.fullmatch(row["state"]):
        return "state must be 2 letters"
    if not _is_day(row["source_date"]):
        return "source_date must be YYYY-MM-DD"
    if date.fromisoformat(row["source_date"]) > today:
        return "source_date is in the future"
    return ""


def check_upload(
    rows: Sequence[Mapping[str, object]], *, today: date
) -> tuple[pd.DataFrame, list[tuple[int, str]]]:
    """
    Split uploaded rows into records that can be taken and rows that cannot.

    Returns:
        The accepted records with ``RECORD_COLUMNS``, and ``(row number, reason)`` for
        the rest, counting from 1.
    """
    accepted: dict[str, Row] = {}
    rejected: list[tuple[int, str]] = []
    for number, sent in enumerate(rows, start=1):
        row = dict.fromkeys(RECORD_COLUMNS, "")
        row.update((k, v) for k, v in _text(sent).items() if k in row)
        reason = _problem(row, today)
        if not reason and row["record_id"] in accepted:
            reason = "record_id is repeated in this file"
        if reason:
            rejected.append((number, reason))
        else:
            accepted[row["record_id"]] = row
    return rows_to_frame(RECORD_COLUMNS, list(accepted.values())), rejected


def _stamp(value: object) -> str:
    """A time from the database, written the same way on every run."""
    when = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    return when.strftime("%Y-%m-%dT%H:%M:%S+00:00")


def _refusal(row: Row, records: set[str], known: set[str], gone: set[str]) -> str:
    """Why a stored decision cannot be applied, or an empty string."""
    if row["kind"] != "match":
        return "the app takes match decisions only"
    try:
        validate_decision(row["kind"], row["decision"], row["chosen_id"], known)
    except ValueError as exc:
        return str(exc)
    if not row["reviewer"]:
        return "the decision names no reviewer"
    if row["item_id"] not in records:
        return "there is no such record"
    if row["chosen_id"] in gone:
        return "that NPI is deactivated"
    return ""


def check_decisions(
    rows: Sequence[Mapping[str, object]], run: Run, registry: pd.DataFrame
) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """
    Split stored decisions into those a run can apply and those it cannot.

    Args:
        rows: Rows with ``DECISION_COLUMNS``.
        run: The last good run.
        registry: The NPPES rows the next run matches against.

    Returns:
        The usable decisions, and ``(item id, reason)`` for the rest.
    """
    records = set(run.matches["record_id"].astype(str))
    providers = as_dicts(registry)[1]
    known = {r["npi"] for r in providers}
    gone = {r["npi"] for r in providers if r.get("status") == "deactivated"}
    usable: list[Row] = []
    refused: list[tuple[str, str]] = []
    for sent in rows:
        row = _text(sent)
        reason = _refusal(row, records, known, gone)
        if reason:
            refused.append((row["item_id"], reason))
            continue
        row["decided_at"] = _stamp(sent["decided_at"])
        usable.append({c: row[c] for c in DECISION_COLUMNS})
    return rows_to_frame(list(DECISION_COLUMNS), usable), refused


def _now() -> str:
    return datetime.now(timezone.utc).replace(tzinfo=None).isoformat()


def _query(cursor: Cursor, sql: str, parameters: Sequence[Any] = ()) -> list[Any]:
    cursor.execute(sql, parameters)
    return cursor.fetchall()


def _claim(connection: Connection) -> tuple[str, str] | None:
    """Take the oldest waiting job: its ID and kind, or ``None``."""
    cursor = connection.cursor()
    waiting = _query(
        cursor,
        "SELECT job_id, kind FROM app.job WHERE status = 'queued' ORDER BY created_at",
    )
    if not waiting:
        return None
    job_id, kind = str(waiting[0][0]), str(waiting[0][1])
    cursor.execute(
        "UPDATE app.job SET status = 'running' WHERE job_id = ? AND status = 'queued'",
        (job_id,),
    )
    taken = cursor.rowcount == 1
    connection.commit()
    return (job_id, kind) if taken else None


def _last_run(cursor: Cursor, root: Path) -> Path:
    """The folder of the newest job that finished well."""
    done = _query(
        cursor,
        "SELECT job_id FROM app.job WHERE status = 'done' ORDER BY finished_at DESC",
    )
    if not done:
        raise ValueError("there is no earlier run: run a seed job first")
    return root / "runs" / str(uuid.UUID(str(done[0][0])))


def _read_upload(cursor: Cursor, upload_id: str, today: date, into: _Pending) -> None:
    """Add one complete upload to what is pending."""
    stored = _query(
        cursor,
        "SELECT row_no, payload FROM app.upload_row WHERE upload_id = ? "
        "ORDER BY row_no",
        (upload_id,),
    )
    numbers: list[int] = []
    rows: list[dict[str, object]] = []
    for number, payload in stored:
        try:
            row: object = json.loads(payload)
        except ValueError:
            row = None
        if isinstance(row, dict):
            numbers.append(int(number))
            rows.append({str(k): v for k, v in row.items()})  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
        else:
            into.refused_rows.append((upload_id, int(number), "the row cannot be read"))
    accepted, rejected = check_upload(rows, today=today)
    into.records.update((r["record_id"], r) for r in as_dicts(accepted)[1])
    into.refused_rows += [(upload_id, numbers[n - 1], why) for n, why in rejected]
    into.uploads.append(upload_id)


def _pending(
    cursor: Cursor, previous: Path, registry: pd.DataFrame, today: date
) -> _Pending:
    """Every decision, and every complete upload no job has taken."""
    found = _Pending()
    waiting = _query(
        cursor,
        "SELECT upload_id, row_count, "
        "(SELECT COUNT(*) FROM app.upload_row r WHERE r.upload_id = u.upload_id) "
        "FROM app.upload u WHERE job_id IS NULL ORDER BY created_at, upload_id",
    )
    for upload_id, expected, held in waiting:
        # A half-sent upload waits until every row has arrived.
        if held == expected:
            _read_upload(cursor, str(upload_id), today, found)
    stored = _query(
        cursor,
        f"SELECT {', '.join(DECISION_COLUMNS)} FROM app.decision "  # noqa: S608
        "ORDER BY decided_at, item_id",
    )
    rows: list[dict[str, object]] = [
        {str(c): v for c, v in zip(DECISION_COLUMNS, values, strict=True)}
        for values in stored
    ]
    found.decisions, found.refused = check_decisions(rows, load_run(previous), registry)
    return found


def _record_outcome(cursor: Cursor, job_id: str, found: _Pending) -> str:
    """Mark what was taken and what was refused; return the job's message."""
    for upload_id in found.uploads:
        cursor.execute(
            "UPDATE app.upload SET job_id = ? WHERE upload_id = ?", (job_id, upload_id)
        )
    for upload_id, number, reason in found.refused_rows:
        cursor.execute(
            "UPDATE app.upload_row SET error = ? WHERE upload_id = ? AND row_no = ?",
            (reason[:_LONGEST_MESSAGE], upload_id, number),
        )
    cursor.execute("UPDATE app.decision SET error = NULL")
    for item_id, reason in found.refused:
        cursor.execute(
            "UPDATE app.decision SET error = ? WHERE item_id = ?",
            (reason[:_LONGEST_MESSAGE], item_id),
        )
    return f"{len(found.records)} rows accepted, {len(found.refused_rows)} rejected"


def _finish(cursor: Cursor, job_id: str, status: str, message: str) -> None:
    cursor.execute(
        "UPDATE app.job SET status = ?, message = ?, finished_at = ? WHERE job_id = ?",
        (status, message[:_LONGEST_MESSAGE], _now(), job_id),
    )


def _do(
    connection: Connection,
    root: Path,
    job: tuple[str, str],
    client: LLMClient | None,
    settings: AdjudicatorSettings | None,
    today: date,
) -> Run:
    job_id, kind = job
    # The ID came from a browser and becomes a folder name.
    try:
        out = root / "runs" / str(uuid.UUID(job_id))
    except ValueError:
        raise ValueError("the job ID is not a GUID") from None
    data = root / "data"
    registry = read_csv(data / "registry.csv")
    cursor = connection.cursor()
    found = _Pending()
    previous = delta = decisions = None
    if kind == "refresh":
        previous = _last_run(cursor, root)
        found = _pending(cursor, previous, registry, today)
        out.mkdir(parents=True, exist_ok=True)
        delta, decisions = out / "app_delta.csv", out / "app_decisions.csv"
        rows_to_frame(RECORD_COLUMNS, list(found.records.values())).to_csv(
            delta, index=False
        )
        found.decisions.to_csv(decisions, index=False)
    run = run_folder(
        data,
        out,
        previous=previous,
        delta=delta,
        decisions=decisions,
        client=client,
        settings=settings,
    )
    publish(cursor, serving_tables(run, registry))
    _finish(cursor, job_id, "done", _record_outcome(cursor, job_id, found))
    # This one commit makes the new tables visible and this run the last good one.
    connection.commit()
    return run


def run_next_job(
    connection: Connection,
    root: Path,
    *,
    client: LLMClient | None = None,
    settings: AdjudicatorSettings | None = None,
    today: date | None = None,
) -> Run | None:
    """
    Do the waiting job, if there is one.

    A ``seed`` job runs everything in ``root/data``. A ``refresh`` job updates the last
    good run with the uploads and decisions in the app database.

    Args:
        connection: The app database, with autocommit off.
        root: The folder holding ``data`` and ``runs``.
        client: The model for doubtful records, or ``None``.
        settings: How the model is asked.
        today: Uploaded records may not be dated after this day.

    Returns:
        The new run, or ``None`` when no job was waiting.

    Raises:
        Exception: Whatever stopped the job, after it was marked failed and every
            other change undone.
    """
    job = _claim(connection)
    if job is None:
        return None
    try:
        return _do(connection, root, job, client, settings, today or date.today())
    except Exception as exc:
        connection.rollback()
        _finish(connection.cursor(), job[0], "failed", str(exc))
        connection.commit()
        raise
