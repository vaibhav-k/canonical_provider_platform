# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
"""Matching in parts gives what matching everything at once gives."""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd
import pytest

from canonical.hard_cases import records_and_registry
from canonical.registries import big_registry
from npifinder.canonical.match import (
    in_other_states,
    match_records,
    score_partition,
)
from npifinder.canonical.npicheck import npi_status
from npifinder.canonical.partition import (
    buckets,
    first_names,
    reachable,
    record_keys,
    reference_for,
)
from npifinder.canonical.pipeline import standardise
from npifinder.canonical.volume import block_records, taxonomy_for
from npifinder.stress import as_dicts

_OWN = ("record_id", "npi", "outcome", "score", "reason", "method", "candidates")


def _split() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The records to score, those with a usable NPI, and the registry."""
    records, registry = records_and_registry()
    status = npi_status(records, registry)
    valid = records[status == "valid"]
    return records[status != "valid"], valid, registry


def _ordered(tables: list[pd.DataFrame]) -> list[dict[str, str]]:
    return sorted(
        (r for t in tables for r in as_dicts(t)[1]), key=lambda r: r["record_id"]
    )


def test_scoring_halves_equals_scoring_all() -> None:
    rest, valid, registry = _split()
    middle = len(rest) // 2

    halves = [
        score_partition(part, registry, valid)
        for part in (rest.iloc[:middle], rest.iloc[middle:])
    ]

    assert _ordered(halves) == _ordered([score_partition(rest, registry, valid)])


def test_scoring_each_state_against_its_reference_equals_the_whole() -> None:
    rest, valid, registry = _split()
    names = first_names(registry)
    carried = {number.strip() for number in valid["npi"]}
    states = rest["state"].str.strip().str.upper()

    parts = []
    for state in sorted(set(states)):
        held, pool = reference_for(state, registry, valid)
        parts.append(
            score_partition(
                rest[states == state],
                held,
                pool,
                across_states=False,
                carried=carried,
                names=names,
            )
        )

    whole = score_partition(rest, registry, valid, across_states=False)
    assert _ordered(parts) == _ordered([whole])


def test_scoring_agrees_with_match_records() -> None:
    records, registry = records_and_registry()
    rest, valid, _ = _split()

    scored = _ordered([score_partition(rest, registry, valid)])
    matched = {
        r["record_id"]: r for r in as_dicts(match_records(records, registry)[0])[1]
    }

    for row in scored:
        assert [row[c] for c in _OWN] == [matched[row["record_id"]][c] for c in _OWN]


def test_a_blank_state_gets_the_whole_reference() -> None:
    _, valid, registry = _split()

    held, pool = reference_for("", registry, valid)

    assert (len(held), len(pool)) == (len(registry), len(valid))


def test_a_state_gets_its_rows_and_the_entries_its_pool_names() -> None:
    _, valid, registry = _split()

    held, pool = reference_for("TX", registry, valid)

    assert set(pool["state"].str.strip().str.upper()) <= {"TX", ""}
    assert set(pool["npi"].str.strip()) <= set(held["npi"])
    assert set(registry[registry["state"] == "TX"]["npi"]) <= set(held["npi"])
    assert len(held) < len(registry)


def test_a_large_state_is_split_into_several_tasks() -> None:
    assert buckets({"TX": 4001, "AR": 1}, per_task=2000) == {"TX": 3, "AR": 1}


def test_the_other_state_check_can_be_done_afterwards() -> None:
    rest, valid, registry = _split()
    later = _ordered([score_partition(rest, registry, valid, across_states=False)])
    unplaced = rest[
        rest["record_id"].isin(
            [r["record_id"] for r in later if r["outcome"] == "clustered"]
        )
    ]

    found = in_other_states(unplaced, registry)
    checked = [row | found.get(row["record_id"], {}) for row in later]

    assert found
    assert checked == _ordered([score_partition(rest, registry, valid)])


def _volume() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """As ``_split``, for generated records of a few hundred providers."""
    registry = big_registry(280)
    records = standardise(
        block_records(registry.iloc[:60], 0, per_provider=20),
        taxonomy_for(registry["specialty"]),
    )
    status = npi_status(records, registry)
    return records[status != "valid"], records[status == "valid"], registry


@pytest.mark.parametrize("data", [_split, _volume])
def test_scoring_small_tasks_on_their_reachable_rows_equals_the_whole(
    data: Callable[[], tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]],
) -> None:
    rest, valid, registry = data()
    names = first_names(registry)
    carried = {number.strip() for number in valid["npi"]}
    ordered = rest.sort_values("last_name")

    parts = []
    for start in range(0, len(ordered), 7):
        task = ordered.iloc[start : start + 7]
        held, pool = reachable(task, registry, valid)
        parts.append(
            score_partition(
                task,
                held,
                pool,
                across_states=False,
                carried=carried,
                names=names,
            )
        )

    whole = score_partition(rest, registry, valid, across_states=False)
    assert _ordered(parts) == _ordered([whole])


def test_a_task_is_given_only_the_rows_it_can_reach() -> None:
    rest, valid, registry = _volume()

    held, pool = reachable(rest.iloc[:3], registry, valid)

    assert 0 < len(held) < len(registry)
    assert len(pool) < len(valid)
    assert set(pool["npi"].str.strip()) <= set(held["npi"])


def test_a_record_that_reaches_nothing_is_still_scored() -> None:
    rest, valid, registry = _volume()
    lost = rest.iloc[:1].assign(
        first_name="Qx", last_name="Zzyzx", phone="", zip="", state="TX"
    )

    held, pool = reachable(lost, registry, valid)
    scored = score_partition(lost, held, pool, across_states=False)

    assert (len(held), len(pool)) == (0, 0)
    assert list(scored["outcome"]) == ["clustered"]


def test_record_keys_carry_the_surname_used_to_deal_records_to_tasks() -> None:
    rest, _, _ = _volume()

    keys = record_keys(rest.iloc[:2])

    assert set(keys["record_id"]) == set(rest.iloc[:2]["record_id"])
    assert set(keys["side"]) == {"registry", "pool"}
    assert (keys["name"] != "").all()
