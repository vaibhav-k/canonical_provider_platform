"""Tests for the test data in which values change on known dates."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pandas as pd
import pytest

from npifinder.canonical.changes import Changed, change_values
from npifinder.canonical.slice import RECORD_COLUMNS
from npifinder.schema import ANSWER_KEY_COLUMNS
from npifinder.stress import as_dicts, rows_to_frame

AS_OF = date(2026, 12, 21)
PHONE = "(512) 555-0100"
ADDRESS = "100 Main St"
OTHER = "900 Oak Ave"


def _record(record_id: str, **changes: str) -> dict[str, str]:
    row = dict.fromkeys(RECORD_COLUMNS, "") | {
        "record_id": record_id,
        "source_system": f"SRC-{record_id}",
        "npi": "1",
        "address": ADDRESS,
        "city": "Austin",
        "state": "TX",
        "zip": "78701",
        "phone": PHONE,
        "source_date": "2021-01-01",
        "hours": "Mon-Fri 08:00-17:00",
        "accepting_new_patients": "Y",
    }
    return row | changes


def _make(records: list[dict[str, str]], **options: Any) -> Changed:
    key = [
        dict.fromkeys(ANSWER_KEY_COLUMNS, "")
        | {"record_id": r["record_id"], "true_provider_id": "P1"}
        for r in records
    ]
    return change_values(
        rows_to_frame(RECORD_COLUMNS, records),
        rows_to_frame(RECORD_COLUMNS, [_record("H1", source_system="holdout")]),
        rows_to_frame(ANSWER_KEY_COLUMNS, key),
        rows_to_frame(["source_system", "feed_group"], []),
        as_of=AS_OF,
        **options,
    )


def _rows(frame: pd.DataFrame) -> dict[str, dict[str, str]]:
    return {r["record_id"]: r for r in as_dicts(frame)[1]}


def _today(record_id: str, **changes: str) -> dict[str, str]:
    return _record(record_id, source_date=AS_OF.isoformat(), **changes)


def test_records_dated_after_a_change_give_the_new_value() -> None:
    made = _make([_record("old"), _today("new")], share=1, lag=0)

    truth = _rows(made.holdout)["H1"]
    records = _rows(made.records)
    for field in ("phone", "hours", "accepting_new_patients"):
        assert truth[field] != _record("x")[field]
        assert records["new"][field] == truth[field]
        assert records["old"][field] == _record("x")[field]
    assert truth["address"] == ADDRESS


def test_every_change_is_listed_with_its_date() -> None:
    made = _make([_today("new")], share=1, lag=0, within_days=100)

    changes = as_dicts(made.changes)[1]
    assert {c["field"] for c in changes} == {
        "phone",
        "hours",
        "accepting_new_patients",
    }
    for change in changes:
        day = date.fromisoformat(change["changed_on"])
        assert AS_OF - timedelta(100) <= day < AS_OF
        assert change["old_value"] != change["new_value"]


def test_a_lagging_source_keeps_the_old_value() -> None:
    made = _make([_today("new")], share=1, lag=1)

    assert _rows(made.records)["new"]["phone"] == PHONE
    assert _rows(made.holdout)["H1"]["phone"] != PHONE


def test_blank_and_wrong_values_stay_as_they_are() -> None:
    records = [_today("blank", phone=""), _today("wrong", phone="111-111-1111")]

    made = _make(records, share=1, lag=0)

    assert _rows(made.records)["blank"]["phone"] == ""
    assert _rows(made.records)["wrong"]["phone"] == "111-111-1111"


def test_a_record_of_another_address_is_left_alone() -> None:
    made = _make([_today("away", address=OTHER)], share=1, lag=0)

    assert _rows(made.records)["away"]["phone"] == PHONE


def test_a_move_changes_the_address_and_nothing_else() -> None:
    made = _make([_record("old"), _today("new")], share=0, move_share=1, lag=0)

    truth = _rows(made.holdout)["H1"]
    assert truth["address"] != ADDRESS
    assert _rows(made.records)["new"]["address"] == truth["address"]
    assert _rows(made.records)["old"]["address"] == ADDRESS
    assert _rows(made.records)["new"]["phone"] == PHONE
    assert [c["field"] for c in as_dicts(made.changes)[1]] == ["address"]


def test_the_same_seed_gives_the_same_data() -> None:
    first = _make([_today("new")], share=0.5, seed=4)
    again = _make([_today("new")], share=0.5, seed=4)

    pd.testing.assert_frame_equal(first.records, again.records)
    pd.testing.assert_frame_equal(first.changes, again.changes)


@pytest.mark.parametrize("name", ["share", "move_share", "lag"])
def test_a_share_outside_0_to_1_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match=name):
        _make([_today("new")], **{name: 1.5})
