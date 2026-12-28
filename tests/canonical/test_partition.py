# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
"""Matching in parts gives what matching everything at once gives."""

from __future__ import annotations

import pandas as pd

from canonical.hard_cases import records_and_registry
from npifinder.canonical.match import (
    in_other_states,
    match_records,
    score_partition,
)
from npifinder.canonical.npicheck import npi_status
from npifinder.canonical.partition import buckets, first_names, reference_for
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
