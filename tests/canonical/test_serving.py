"""What the app shows: tables made from a run, and published in one transaction."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from dataclasses import replace
from datetime import date
from functools import cache

import pytest

from canonical.appdb import database, schema
from canonical.registries import big_registry
from npifinder.canonical import serving
from npifinder.canonical.pipeline import Run, run_full
from npifinder.canonical.slice import Slice, build_slice
from npifinder.stress import as_dicts, rows_to_frame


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


@cache
def _tables() -> dict[str, list[dict[str, str]]]:
    tables = serving.serving_tables(_run(), big_registry(80))
    return {name: as_dicts(table)[1] for name, table in tables.items()}


@pytest.fixture
def connection() -> Iterator[sqlite3.Connection]:
    opened = database()
    yield opened
    opened.close()


def test_every_published_column_is_in_the_sql() -> None:
    tables = serving.serving_tables(_run(), big_registry(80))

    for name, table in tables.items():
        assert list(table.columns) == schema()[name][0], name


def test_every_active_site_is_listed_once() -> None:
    sites = _tables()["provider_site"]
    active = [
        r
        for r in as_dicts(_run().canonical.provider_at_location)[1]
        if r["band"] == "active"
    ]

    assert len(sites) == len(active) > 30
    assert len({(r["provider_id"], r["location_id"]) for r in sites}) == len(sites)


def test_every_value_held_is_a_numbered_fact_and_site_facts_name_the_site() -> None:
    facts = _tables()["fact"]

    assert len(facts) == len(_run().canonical.lineage)
    assert len({(r["provider_id"], r["fact_no"]) for r in facts}) == len(facts)
    assert all(r["site"] for r in facts if r["field"] == "phone")
    assert not any(r["site"] for r in facts if r["field"] == "last_name")


def test_the_review_items_are_the_records_with_no_provider() -> None:
    items = _tables()["review_item"]
    waiting = _run().exceptions["record_id"].tolist()

    assert sorted(r["item_id"] for r in items) == sorted(waiting)
    candidates = [c for r in items for c in json.loads(r["candidates"])]
    assert candidates
    assert all(c["name"] and c["npi"] for c in candidates)
    assert not any(c["deactivated"] for c in candidates)


def test_every_record_held_is_listed_so_an_upload_can_say_what_it_replaces() -> None:
    held = {r["record_id"]: r for r in as_dicts(_run().inputs.records)[1]}
    listed = {r["record_id"]: r for r in _tables()["source_record"]}

    assert set(listed) == set(held)
    one = next(iter(held))
    assert listed[one]["address"] == held[one]["address"]
    assert listed[one]["source_system"] == held[one]["source_system"]
    assert held[one]["last_name"] in listed[one]["name"]


def test_a_held_record_keeps_every_other_value_an_upload_could_change() -> None:
    held = {r["record_id"]: r for r in as_dicts(_run().inputs.records)[1]}

    for row in _tables()["source_record"]:
        record = held[row["record_id"]]
        others = json.loads(row["details"])
        shown = {"record_id", "address", "city", "state", "source_system"}
        shown |= {"source_date", "first_name", "middle_name", "last_name", "suffix"}
        assert others == {c: v for c, v in record.items() if c not in shown and v}


def test_a_review_item_shows_what_a_reviewer_compares() -> None:
    held = {r["record_id"]: r for r in as_dicts(_run().inputs.records)[1]}
    known = {r["npi"]: r for r in as_dicts(big_registry(80))[1]}
    items = _tables()["review_item"]

    assert all(r["npi"] == held[r["item_id"]]["npi"] for r in items)
    candidates = [c for r in items for c in json.loads(r["candidates"])]
    for candidate in candidates:
        assert candidate["phone"] == known[candidate["npi"]]["phone"]
        assert candidate["specialty"] == known[candidate["npi"]]["specialty"]


def test_publishing_twice_does_not_double_the_rows(
    connection: sqlite3.Connection,
) -> None:
    tables = serving.serving_tables(_run(), big_registry(80))

    serving.publish(connection.cursor(), tables)
    serving.publish(connection.cursor(), tables)
    connection.commit()

    for name, table in tables.items():
        count = connection.execute(f"SELECT COUNT(*) FROM app.{name}").fetchone()[0]  # noqa: S608
        assert count == len(table), name


def test_a_publish_that_fails_can_be_rolled_back(
    connection: sqlite3.Connection,
) -> None:
    tables = serving.serving_tables(_run(), big_registry(80))
    serving.publish(connection.cursor(), tables)
    connection.commit()
    columns, items = as_dicts(tables["review_item"])
    doubled = tables | {"review_item": rows_to_frame(columns, [items[0], items[0]])}
    cursor = connection.cursor()

    with pytest.raises(sqlite3.IntegrityError):
        serving.publish(cursor, doubled)
    connection.rollback()

    count = connection.execute("SELECT COUNT(*) FROM app.review_item").fetchone()[0]
    assert count == len(tables["review_item"])


def test_a_candidate_carries_its_score_and_the_model_pick() -> None:
    run = _run()
    columns, matches = as_dicts(run.matches)
    waiting = {r["item_id"] for r in _tables()["review_item"]}
    item = next(
        r for r in matches if r["record_id"] in waiting and r["candidate_scores"]
    )
    picked = item["candidates"].split(";")[0]
    leaned = [
        r | ({"leaning": picked, "confidence": "medium"} if r is item else {})
        for r in matches
    ]
    changed = replace(run, matches=rows_to_frame(columns, leaned))

    tables = serving.serving_tables(changed, big_registry(80))

    shown = next(
        r
        for r in as_dicts(tables["review_item"])[1]
        if r["item_id"] == item["record_id"]
    )
    first, *others = json.loads(shown["candidates"])
    assert 0 < first["score"] <= 1
    assert first["ai"] == "medium"
    assert all("ai" not in c for c in others)
