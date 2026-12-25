"""Uploads and decisions are checked, and one job updates what the app shows."""

from __future__ import annotations

import json
import shutil
import sqlite3
import struct
import uuid
from collections.abc import Iterator
from datetime import date, datetime
from functools import cache
from pathlib import Path

import pytest

from canonical.appdb import database
from canonical.registries import big_registry
from npifinder.canonical import appjob
from npifinder.canonical.decisions import DECISION_COLUMNS
from npifinder.canonical.pipeline import Run, run_full
from npifinder.canonical.slice import RECORD_COLUMNS, Slice, build_slice, write_slice
from npifinder.schema import REGISTRY_COLUMNS
from npifinder.stress import as_dicts, rows_to_frame

TODAY = date(2026, 12, 23)


@cache
def _slice() -> Slice:
    return build_slice(
        big_registry(80),
        states=("TX", "OK", "AR"),
        neighbour_zips={"71101"},
        providers=40,
        records_per_provider=8,
    )


@cache
def _run() -> Run:
    return run_full(
        _slice(), registry=big_registry(80), client=None, as_of=date(2026, 12, 21)
    )


def _record(record_id: str = "U1", **fields: str) -> dict[str, str]:
    row = dict.fromkeys(RECORD_COLUMNS, "")
    row.update(
        record_id=record_id,
        source_system="UPLOAD",
        first_name="Zebulon",
        last_name="Quist",
        specialty="Pediatrics",
        address="77 Far Road",
        city="Austin",
        state="TX",
        zip="78799",
        phone="512-555-7777",
        source_date="2026-12-20",
        accepting_new_patients="Y",
    )
    row.update(fields)
    return row


def test_a_good_row_is_accepted_as_written_bar_spaces_and_the_byte_order_mark() -> None:
    row = _record()
    row["\ufeffrecord_id"] = row.pop("record_id")
    row["city"] = "  Austin "

    accepted, rejected = appjob.check_upload([row], today=TODAY)

    assert rejected == []
    assert list(accepted.columns) == RECORD_COLUMNS
    assert as_dicts(accepted)[1] == [_record()]


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"last_name": ""}, "last_name is missing"),
        ({"record_id": ""}, "record_id is missing"),
        ({"npi": "1.23457E+09"}, "npi must be 10 digits"),
        ({"zip": "2134"}, "zip must be 5 or 9 digits"),
        ({"state": "Texas"}, "state must be 2 letters"),
        ({"source_date": "20/12/2026"}, "source_date must be YYYY-MM-DD"),
        ({"source_date": "2026-02-30"}, "source_date must be YYYY-MM-DD"),
        ({"source_date": "2026-12-24"}, "source_date is in the future"),
        ({"address": "x" * 201}, "address is too long"),
        ({"record_id": "r" * 101}, "record_id is too long"),
        ({"first_name": "x" * 101}, "first_name is too long"),
        ({"last_name": "x" * 101}, "last_name is too long"),
    ],
)
def test_a_bad_row_is_rejected_and_the_others_are_not(
    fields: dict[str, str], reason: str
) -> None:
    rows = [_record("U1"), _record("U2") | fields]

    accepted, rejected = appjob.check_upload(rows, today=TODAY)

    assert rejected == [(2, reason)]
    assert accepted["record_id"].tolist() == ["U1"]


def test_a_record_id_repeated_in_a_file_keeps_the_first() -> None:
    rows = [_record("U1"), _record("U1", city="Dallas")]

    accepted, rejected = appjob.check_upload(rows, today=TODAY)

    assert rejected == [(2, "record_id is repeated in this file")]
    assert accepted["city"].tolist() == ["Austin"]


def _decision(item_id: str, chosen: str = "", **fields: object) -> dict[str, object]:
    row: dict[str, object] = {
        "item_id": item_id,
        "kind": "match",
        "decision": "match" if chosen else "new_provider",
        "chosen_id": chosen,
        "note": None,
        "reviewer": "asha@example.com",
        "decided_at": datetime(2026, 12, 23, 10, 5, 9),
    }
    return row | fields


def _waiting() -> str:
    return _run().exceptions["record_id"].tolist()[0]


def test_a_usable_decision_is_written_the_same_way_every_time() -> None:
    npi = as_dicts(big_registry(80))[1][0]["npi"]

    for stamp in (datetime(2026, 12, 23, 10, 5, 9), "2026-12-23 10:05:09"):
        usable, refused = appjob.check_decisions(
            [_decision(_waiting(), npi, decided_at=stamp)], _run(), big_registry(80)
        )

        assert refused == []
        assert tuple(usable.columns) == DECISION_COLUMNS
        assert as_dicts(usable)[1][0]["decided_at"] == "2026-12-23T10:05:09+00:00"
        assert as_dicts(usable)[1][0]["note"] == ""


def test_one_bad_decision_does_not_stop_the_rest() -> None:
    providers = as_dicts(big_registry(80))[1]
    gone = providers[1]["npi"]
    for row in providers:
        row["status"] = "deactivated" if row["npi"] == gone else "active"
    registry = rows_to_frame(REGISTRY_COLUMNS, providers)
    other = _run().exceptions["record_id"].tolist()[1]
    rows = [
        _decision(_waiting()),
        _decision("NOPE"),
        _decision(other, gone),
        _decision("A", "1234567890"),
        _decision("B", kind="fact", decision="verify"),
        _decision("C", reviewer=""),
    ]

    usable, refused = appjob.check_decisions(rows, _run(), registry)

    assert usable["item_id"].tolist() == [_waiting()]
    assert dict(refused) == {
        "NOPE": "there is no such record",
        other: "that NPI is deactivated",
        "A": "'1234567890' is not an NPI in the registry",
        "B": "the app takes match decisions only",
        "C": "the decision names no reviewer",
    }


def test_the_token_is_packed_for_the_sql_server_driver() -> None:
    attributes = appjob.token_attributes("ab")

    assert attributes == {1256: struct.pack("<I", 4) + b"a\x00b\x00"}


@pytest.fixture
def connection() -> Iterator[sqlite3.Connection]:
    opened = database()
    yield opened
    opened.close()


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("app")
    write_slice(_slice(), root / "data")
    big_registry(80).to_csv(root / "data" / "registry.csv", index=False)
    return root / "data"


@pytest.fixture
def root(tmp_path: Path, data: Path) -> Path:
    shutil.copytree(data, tmp_path / "data")
    return tmp_path


def _queue(connection: sqlite3.Connection, kind: str = "refresh") -> str:
    job_id = str(uuid.uuid4())
    connection.execute(
        "INSERT INTO app.job (job_id, kind, gate) VALUES (?, ?, 1)", (job_id, kind)
    )
    connection.commit()
    return job_id


def _upload(
    connection: sqlite3.Connection,
    payloads: list[str],
    *,
    row_count: int | None = None,
) -> str:
    upload_id = str(uuid.uuid4())
    connection.execute(
        "INSERT INTO app.upload (upload_id, file_name, row_count) VALUES (?, ?, ?)",
        (upload_id, "new.csv", row_count or len(payloads)),
    )
    connection.executemany(
        "INSERT INTO app.upload_row (upload_id, row_no, payload) VALUES (?, ?, ?)",
        [(upload_id, i, p) for i, p in enumerate(payloads, start=1)],
    )
    connection.commit()
    return upload_id


def _one(connection: sqlite3.Connection, sql: str, *values: str) -> object:
    return connection.execute(sql, values).fetchone()[0]


def _status(connection: sqlite3.Connection, job_id: str) -> object:
    return _one(connection, "SELECT status FROM app.job WHERE job_id = ?", job_id)


def _count(connection: sqlite3.Connection, table: str) -> int:
    return connection.execute(f"SELECT COUNT(*) FROM app.{table}").fetchone()[0]  # noqa: S608


def _seed(connection: sqlite3.Connection, root: Path) -> Run:
    _queue(connection, "seed")
    run = appjob.run_next_job(connection, root, today=TODAY)
    assert run is not None
    return run


def test_with_no_job_waiting_nothing_happens(
    connection: sqlite3.Connection, root: Path
) -> None:
    assert appjob.run_next_job(connection, root) is None


def test_a_seed_job_fills_the_app(connection: sqlite3.Connection, root: Path) -> None:
    job_id = _queue(connection, "seed")

    appjob.run_next_job(connection, root, today=TODAY)

    assert _status(connection, job_id) == "done"
    assert _count(connection, "provider_site") > 30
    assert _count(connection, "review_item") > 1
    assert (root / "runs" / job_id / "run.json").is_file()


def test_an_uploaded_record_becomes_searchable_and_bad_rows_are_explained(
    connection: sqlite3.Connection, root: Path
) -> None:
    _seed(connection, root)
    upload_id = _upload(
        connection,
        [json.dumps(_record("U1")), json.dumps(_record("U2", zip="1")), "not json"],
    )
    job_id = _queue(connection)

    run = appjob.run_next_job(connection, root, today=TODAY)

    assert run is not None
    assert "U1" in set(run.matches["record_id"])
    found = "SELECT COUNT(*) FROM app.provider_site WHERE name = ?"
    assert _one(connection, found, "Zebulon Quist") == 1
    errors = connection.execute(
        "SELECT row_no, error FROM app.upload_row WHERE error IS NOT NULL ORDER BY 1"
    ).fetchall()
    assert errors == [(2, "zip must be 5 or 9 digits"), (3, "the row cannot be read")]
    taken = "SELECT job_id FROM app.upload WHERE upload_id = ?"
    assert _one(connection, taken, upload_id) == job_id
    message = "SELECT message FROM app.job WHERE job_id = ?"
    assert _one(connection, message, job_id) == "1 rows accepted, 2 rejected"


def test_a_half_sent_upload_waits(connection: sqlite3.Connection, root: Path) -> None:
    _seed(connection, root)
    _upload(connection, [json.dumps(_record("U1"))], row_count=2)
    _queue(connection)

    run = appjob.run_next_job(connection, root, today=TODAY)

    assert run is not None
    assert "U1" not in set(run.matches["record_id"])
    assert _one(connection, "SELECT job_id FROM app.upload") is None


def test_a_decision_takes_its_record_out_of_review(
    connection: sqlite3.Connection, root: Path
) -> None:
    item = _seed(connection, root).exceptions["record_id"].tolist()[0]
    insert = "INSERT INTO app.decision (item_id, decision, reviewer) VALUES (?, ?, ?)"
    connection.execute(insert, (item, "new_provider", "asha"))
    connection.execute(insert, ("NOPE", "new_provider", "asha"))
    connection.commit()
    job_id = _queue(connection)

    appjob.run_next_job(connection, root, today=TODAY)

    waiting = "SELECT COUNT(*) FROM app.review_item WHERE item_id = ?"
    assert _one(connection, waiting, item) == 0
    error = "SELECT error FROM app.decision WHERE item_id = ?"
    assert _one(connection, error, "NOPE") == "there is no such record"
    assert _one(connection, error, item) is None
    assert _status(connection, job_id) == "done"

    again = _queue(connection)
    appjob.run_next_job(connection, root, today=TODAY)

    assert _status(connection, again) == "done"
    assert _one(connection, waiting, item) == 0
    assert _one(connection, error, item) is None


def test_a_failed_job_changes_nothing_and_the_next_one_works(
    connection: sqlite3.Connection, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(connection, root)
    before = _count(connection, "provider_site")
    _upload(connection, [json.dumps(_record("U1"))])
    failed = _queue(connection)

    def broken(*_args: object) -> None:
        raise RuntimeError("publish broke")

    with monkeypatch.context() as patched:
        patched.setattr(appjob, "publish", broken)
        with pytest.raises(RuntimeError, match="publish broke"):
            appjob.run_next_job(connection, root, today=TODAY)

    assert _status(connection, failed) == "failed"
    assert _count(connection, "provider_site") == before
    assert _one(connection, "SELECT job_id FROM app.upload") is None
    _queue(connection)
    run = appjob.run_next_job(connection, root, today=TODAY)
    assert run is not None
    assert "U1" in set(run.matches["record_id"])


def test_a_refresh_before_any_seed_fails_with_advice(
    connection: sqlite3.Connection, root: Path
) -> None:
    job_id = _queue(connection)

    with pytest.raises(ValueError, match="run a seed job first"):
        appjob.run_next_job(connection, root, today=TODAY)

    assert _status(connection, job_id) == "failed"


def test_a_job_id_that_is_not_a_guid_never_becomes_a_folder(
    connection: sqlite3.Connection, root: Path
) -> None:
    connection.execute(
        "INSERT INTO app.job (job_id, kind, gate) VALUES ('../data', 'seed', 1)"
    )
    connection.commit()

    with pytest.raises(ValueError, match="GUID"):
        appjob.run_next_job(connection, root, today=TODAY)

    assert _status(connection, "../data") == "failed"


@pytest.mark.parametrize("decision", ["new_provider", "match"])
def test_removing_an_applied_decision_puts_the_record_back_in_review(
    connection: sqlite3.Connection, root: Path, decision: str
) -> None:
    first = _seed(connection, root)
    item = first.exceptions["record_id"].tolist()[0]
    chosen = ""
    if decision == "match":
        matches = {r["record_id"]: r for r in as_dicts(first.matches)[1]}
        chosen = matches[item]["candidates"].split(";")[0]
    before = connection.execute(
        "SELECT * FROM app.provider_site ORDER BY provider_id, location_id"
    ).fetchall()
    connection.execute(
        "INSERT INTO app.decision (item_id, decision, chosen_id, reviewer) "
        "VALUES (?, ?, ?, ?)",
        (item, decision, chosen, "asha"),
    )
    _queue(connection)
    appjob.run_next_job(connection, root, today=TODAY)
    waiting = "SELECT COUNT(*) FROM app.review_item WHERE item_id = ?"
    assert _one(connection, waiting, item) == 0

    connection.execute("DELETE FROM app.decision WHERE item_id = ?", (item,))
    again = _queue(connection)
    appjob.run_next_job(connection, root, today=TODAY)

    assert _status(connection, again) == "done"
    assert _one(connection, waiting, item) == 1
    after = connection.execute(
        "SELECT * FROM app.provider_site ORDER BY provider_id, location_id"
    ).fetchall()
    assert after == before
