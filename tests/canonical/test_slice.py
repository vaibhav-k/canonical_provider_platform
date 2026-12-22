"""The demo slice: three states, about 30 records a provider, with truth kept aside."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import pandas as pd
import pytest

from canonical.registries import big_registry, npi
from npifinder.canonical.slice import (
    RECORD_COLUMNS,
    Slice,
    build_slice,
    pull_rule,
    refresh,
    write_slice,
)
from npifinder.stress import as_dicts

STATES = ("TX", "OK", "AR")
NEIGHBOURS = frozenset({"71101"})


@cache
def _slice(seed: int = 0) -> Slice:
    return build_slice(
        big_registry(),
        states=STATES,
        neighbour_zips=NEIGHBOURS,
        providers=120,
        records_per_provider=30,
        seed=seed,
    )


def _record(record_id: str, state: str, zip_code: str, number: str) -> dict[str, str]:
    row = dict.fromkeys(RECORD_COLUMNS, "")
    row.update(record_id=record_id, state=state, zip=zip_code, npi=number)
    return row


def test_provider_pull_rule_keeps_out_of_state_locations() -> None:
    records = pd.DataFrame(
        [
            _record("R1", "TX", "75001", npi(1)),
            _record("R2", "LA", "70801", npi(1)),
            _record("R3", "LA", "70801", npi(2)),
        ]
    )
    owner = {"R1": "a", "R2": "a", "R3": "b"}

    kept = pull_rule(records, owner, states=STATES, neighbour_zips=NEIGHBOURS)

    assert kept["record_id"].tolist() == ["R1", "R2"]


def test_no_npi_records_outside_states_need_a_neighbour_zip() -> None:
    records = pd.DataFrame(
        [
            _record("R1", "TX", "75001", ""),
            _record("R2", "LA", "71101-1234", ""),
            _record("R3", "LA", "70801", ""),
            _record("R4", "LA", "70801", "1234567894"),
        ]
    )
    owner = dict.fromkeys(records["record_id"], "a")

    kept = pull_rule(records, owner, states=STATES, neighbour_zips=NEIGHBOURS)

    assert kept["record_id"].tolist() == ["R1", "R2"]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_missing_or_invalid_npi_share_is_about_31_percent(seed: int) -> None:
    status = _slice(seed).answer_key["npi_status"]

    share = status.isin(["missing", "invalid_checksum"]).mean()

    assert 0.29 <= share <= 0.33


def test_records_and_answer_key_cover_each_other() -> None:
    data = _slice()

    assert list(data.records.columns) == list(RECORD_COLUMNS)
    assert data.records["record_id"].is_unique
    assert data.records["record_id"].tolist() == data.answer_key["record_id"].tolist()


def test_verified_share_is_9_to_10_percent_and_holdout_is_not_in_it() -> None:
    data = _slice()

    providers = data.answer_key["true_npi"].nunique()
    verified = set(data.verified["npi"])
    holdout = set(data.holdout["npi"])

    assert 0.09 <= len(verified) / providers <= 0.10
    assert holdout
    assert not holdout & verified
    assert data.verified["source_system"].str.startswith("verified_").all()


def test_some_providers_have_a_second_location() -> None:
    data = _slice()

    sites = data.holdout.groupby("npi")["address"].nunique()

    assert (data.verified.groupby("npi")["address"].nunique() > 1).any()
    assert (sites > 1).any()


def test_specialty_is_spelled_differently_across_systems() -> None:
    data = _slice()
    taxonomy = data.taxonomy

    spellings = {s for s, name in taxonomy.items() if name == "Family Medicine"}

    assert len(spellings & set(data.records["specialty"])) >= 3
    assert set(data.records["specialty"]) - {""} <= set(taxonomy)


def test_records_have_hours_and_accepting_flag() -> None:
    records = _slice().records

    assert set(records["accepting_new_patients"]) <= {"Y", "N", ""}
    assert (records["hours"] != "").mean() > 0.8


def test_every_source_system_has_a_feed_group() -> None:
    data = _slice()
    grouped = set(data.feeds["source_system"])

    assert set(data.records["source_system"]) <= grouped
    assert set(data.verified["source_system"]) <= grouped
    assert data.feeds["feed_group"].nunique() < len(data.feeds)


def test_same_seed_same_slice() -> None:
    again = build_slice(
        big_registry(),
        states=STATES,
        neighbour_zips=NEIGHBOURS,
        providers=120,
        records_per_provider=30,
        seed=0,
    )

    pd.testing.assert_frame_equal(again.records, _slice().records)
    pd.testing.assert_frame_equal(again.holdout, _slice().holdout)


def test_refresh_changes_a_share_of_records_and_dates_them_later() -> None:
    data = _slice()

    delta = refresh(data, changed=0.05, seed=1)

    assert len(delta) == round(len(data.records) * 0.05)
    _, rows = as_dicts(data.records)
    before = {r["record_id"]: r for r in rows}
    _, changed = as_dicts(delta)
    assert all(
        r["source_date"] > before[r["record_id"]]["source_date"] for r in changed
    )
    assert all(r["phone"] != before[r["record_id"]]["phone"] for r in changed)


@pytest.mark.parametrize(
    ("providers", "records", "changed"), [(0, 30, 0.05), (5, 0, 0.05), (5, 3, 2.0)]
)
def test_sizes_out_of_range_are_refused(
    providers: int, records: int, changed: float
) -> None:
    with pytest.raises(ValueError, match="must be"):
        refresh(
            build_slice(
                big_registry(),
                states=STATES,
                neighbour_zips=NEIGHBOURS,
                providers=providers,
                records_per_provider=records,
            ),
            changed=changed,
        )


def test_a_registry_with_nobody_in_the_states_is_refused() -> None:
    with pytest.raises(ValueError, match="no provider"):
        build_slice(big_registry(), states=("NY",), neighbour_zips=frozenset())


def test_write_slice_writes_every_table(tmp_path: Path) -> None:
    write_slice(_slice(), tmp_path)

    written = sorted(p.name for p in tmp_path.glob("*.csv"))

    assert written == [
        "answer_key.csv",
        "feeds.csv",
        "holdout.csv",
        "npi_registry.csv",
        "records.csv",
        "taxonomy.csv",
        "verified.csv",
    ]
