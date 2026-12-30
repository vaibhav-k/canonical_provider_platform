"""The narrow candidate rules for a large registry keep the cases that matter."""

from __future__ import annotations

import pytest

from npifinder.matchers import BlockIndex, blocking_keys, narrow_blocking_keys
from npifinder.normalize import Row, prepare
from npifinder.stress import rows_to_frame


def row(**fields: str) -> Row:
    values = {
        "record_id": "R1",
        "npi": "",
        "first_name": "Robert",
        "last_name": "Patel",
        "state": "TX",
        "zip": "",
        "phone": "",
        "address": "",
    } | fields
    return prepare(rows_to_frame(list(values), [values]))[0]


def found(reference: Row, record: Row) -> bool:
    return BlockIndex([reference], narrow_blocking_keys).candidates(record) == [0]


@pytest.mark.parametrize(
    "record",
    [
        {},
        {"first_name": "R."},
        {"first_name": "Bob"},
        {"first_name": "Patel", "last_name": "Robert"},
        {"last_name": "Patell"},
    ],
    ids=["same", "initial", "nickname", "swapped", "typo late in surname"],
)
def test_a_name_variant_is_still_compared(record: dict[str, str]) -> None:
    assert found(row(), row(**record))


@pytest.mark.parametrize(
    "shared",
    [
        {"phone": "214-555-0101"},
        {"zip": "75001", "address": "12 Oak Street"},
    ],
    ids=["phone", "address"],
)
def test_a_shared_phone_or_address_is_compared(shared: dict[str, str]) -> None:
    other = row(first_name="Maria", last_name="Lopez", **shared)

    assert found(row(**shared), other)


@pytest.mark.parametrize(
    "record",
    [
        {"first_name": "Ramona", "last_name": "Price"},
        {"first_name": "Maria", "last_name": "Patel"},
        {"state": "OK"},
    ],
    ids=["same initials only", "same surname only", "another state"],
)
def test_a_weak_likeness_is_not_compared(record: dict[str, str]) -> None:
    assert not found(row(), row(**record))


@pytest.mark.parametrize(
    "record",
    [{"first_name": ""}, {"last_name": "", "first_name": "Patel"}],
    ids=["no first name", "one name only"],
)
def test_an_incomplete_name_is_compared_as_widely_as_before(
    record: dict[str, str],
) -> None:
    broad = BlockIndex([row()]).candidates(row(**record))

    narrow = BlockIndex([row()], narrow_blocking_keys).candidates(row(**record))

    assert narrow == broad


def test_an_index_built_narrow_can_still_be_searched_broadly() -> None:
    index = BlockIndex([row()], narrow_blocking_keys)
    same_initials = row(first_name="Ramona", last_name="Price")

    assert index.candidates(same_initials) == []
    assert index.candidates(same_initials, blocking_keys) == [0]
