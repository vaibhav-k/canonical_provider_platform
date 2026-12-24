"""Records without an NPI are grouped, and every ID survives a rerun."""

from __future__ import annotations

import pandas as pd
import pytest
from factories import VALID_NPI

from npifinder.canonical.ids import (
    assign_ids,
    cluster_unmatched,
    location_id,
    provider_id,
    street_without_unit,
)
from npifinder.normalize import norm_street


def _record(record_id: str, **fields: str) -> dict[str, str]:
    row = {
        "record_id": record_id,
        "npi": "",
        "first_name": "Robert",
        "middle_name": "",
        "last_name": "Patel",
        "suffix": "",
        "specialty": "Cardiology",
        "address": "12 Oak Street",
        "suite": "",
        "city": "Dallas",
        "state": "TX",
        "zip": "75001",
        "phone": "214-555-0101",
    }
    row.update(fields)
    return row


def test_two_records_of_one_person_cluster() -> None:
    records = pd.DataFrame(
        [_record("R2"), _record("R1", first_name="Bob", address="12 Oak St")]
    )

    assert cluster_unmatched(records) == {"R1": "R1", "R2": "R1"}


def test_namesakes_with_different_suffixes_stay_apart() -> None:
    records = pd.DataFrame(
        [_record("R1", suffix="Sr"), _record("R2", suffix="Jr"), _record("R3")]
    )

    clusters = cluster_unmatched(records)

    assert clusters["R1"] != clusters["R2"]


def test_input_order_does_not_change_the_clusters() -> None:
    rows = [_record("R1"), _record("R2", suffix="Jr"), _record("R3", suffix="Sr")]

    forward = cluster_unmatched(pd.DataFrame(rows))

    assert cluster_unmatched(pd.DataFrame(rows[::-1])) == forward


def test_a_new_id_comes_from_the_group_key_and_a_rerun_keeps_it() -> None:
    groups = {"R1": VALID_NPI, "R2": VALID_NPI}

    ids, merged = assign_ids(groups, {}, {})
    again, merged_again = assign_ids(groups, ids, {ids["R1"]: "2026-12-01"})

    assert ids == dict.fromkeys(groups, provider_id(VALID_NPI))
    assert (again, merged, merged_again) == (ids, [], [])


def test_adding_records_keeps_existing_ids() -> None:
    previous = {"R1": "Pold"}

    ids, merged = assign_ids({"R1": "R1", "R0": "R1"}, previous, {})

    assert ids == {"R1": "Pold", "R0": "Pold"}
    assert merged == []


def test_a_merge_keeps_the_earlier_id_and_reports_the_pair() -> None:
    previous = {"R1": "Pb", "R2": "Pa"}
    seen = {"Pb": "2026-01-01", "Pa": "2026-02-01"}

    ids, merged = assign_ids({"R1": "k", "R2": "k"}, previous, seen)

    assert set(ids.values()) == {"Pb"}
    assert merged == [("Pa", "Pb")]


def test_a_merge_of_ids_issued_the_same_day_keeps_the_smaller() -> None:
    previous = {"R1": "Pb", "R2": "Pa"}

    ids, _ = assign_ids({"R1": "k", "R2": "k"}, previous, {})

    assert set(ids.values()) == {"Pa"}


def test_a_split_leaves_the_id_with_the_larger_part() -> None:
    previous: dict[str, str] = dict.fromkeys(("R1", "R2", "R3"), "Pa")

    ids, merged = assign_ids({"R1": "x", "R2": "y", "R3": "y"}, previous, {})

    assert ids["R2"] == ids["R3"] == "Pa"
    assert ids["R1"] == provider_id("x")
    assert merged == []


def test_a_split_never_reissues_the_id_it_left() -> None:
    taken = provider_id("x")
    previous: dict[str, str] = dict.fromkeys(("R1", "R2", "R3"), taken)

    ids, _ = assign_ids({"R1": "x", "R2": "y", "R3": "y"}, previous, {})

    assert ids["R1"] != ids["R2"]


def test_location_id_ignores_case_and_street_spelling() -> None:
    first = location_id("12 Oak Street", "Dallas", "TX", "75001")

    assert location_id("12 OAK ST.", "DALLAS", "tx", "75001-1234") == first
    assert location_id("14 Oak Street", "Dallas", "TX", "75001") != first


@pytest.mark.parametrize(
    "written",
    [
        "12 Oak St Ste 200",
        "12 Oak Street, Suite 200",
        "12 Oak St #200",
        "12 Oak St Unit B",
        "12 Oak St Apt. 4C",
    ],
)
def test_a_unit_typed_into_the_street_is_not_part_of_the_location(written: str) -> None:
    assert street_without_unit(written) == "12 oak st"
    assert location_id(written, "Dallas", "TX", "75001") == location_id(
        "12 Oak St", "Dallas", "TX", "75001"
    )


@pytest.mark.parametrize("street", ["100 Suite Dr", "12 Unit Road", "Ste 200"])
def test_a_street_that_only_looks_like_a_unit_is_kept(street: str) -> None:
    assert street_without_unit(street) == norm_street(street)
