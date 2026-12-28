# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
"""Synthetic records at volume, built one block of providers at a time."""

from __future__ import annotations

import pytest

from canonical.registries import big_registry
from npifinder.canonical.slice import RECORD_COLUMNS
from npifinder.canonical.volume import block_records, providers_needed, taxonomy_for
from npifinder.npi import is_valid_npi


def test_providers_needed_rounds_up() -> None:
    assert providers_needed(1_000_000, 30) == 33_334
    assert providers_needed(60, 30) == 2


def test_providers_needed_refuses_a_size_below_one() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        providers_needed(0, 30)


def test_a_block_has_every_record_of_every_provider() -> None:
    records = block_records(big_registry(40), 7, per_provider=10, seed=0)

    assert list(records.columns) == list(RECORD_COLUMNS)
    assert len(records) == 400
    assert records["record_id"].str.startswith("B7-").all()
    assert records["record_id"].is_unique


def test_record_ids_do_not_repeat_across_blocks() -> None:
    providers = big_registry(10)

    first = block_records(providers, 0, per_provider=5)
    second = block_records(providers, 1, per_provider=5)

    assert not set(first["record_id"]) & set(second["record_id"])


def test_about_31_percent_of_records_have_no_usable_npi() -> None:
    records = block_records(big_registry(100), 0, per_provider=30)

    unusable = sum(not is_valid_npi(v) for v in records["npi"])

    assert unusable == round(len(records) * 0.31)


def test_a_block_does_not_depend_on_the_order_of_its_providers() -> None:
    providers = big_registry(20)
    shuffled = providers.sample(frac=1, random_state=1)

    first = block_records(providers, 3, per_provider=8, seed=5)
    second = block_records(shuffled, 3, per_provider=8, seed=5)

    assert first.equals(second)


def test_the_taxonomy_knows_every_spelling_in_the_records() -> None:
    providers = big_registry(60)
    records = block_records(providers, 0, per_provider=20)

    taxonomy = taxonomy_for(providers["specialty"])

    written = set(records["specialty"]) - {""}
    assert written <= set(taxonomy)
    assert taxonomy["PODIATRIST"] == "Podiatrist"  # the broad specialty alone
