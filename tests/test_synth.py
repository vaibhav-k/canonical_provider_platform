"""Tests for building a source-record dataset from any NPI registry."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from factories import make_registry

from npifinder import schema, synth
from npifinder.npi import is_valid_npi
from npifinder.nppes import COLUMNS
from npifinder.pipeline import load_data_dir
from npifinder.schema import (
    ANSWER_KEY_COLUMNS,
    PAIR_COLUMNS,
    REGISTRY_COLUMNS,
    SOURCE_COLUMNS,
)
from npifinder.stress import as_dicts, rows_to_frame
from npifinder.synth import (
    DEFAULT_AS_OF,
    Dataset,
    NoiseLevels,
    SynthError,
    synthesize,
    write_dataset,
)


@pytest.fixture(scope="module")
def registry() -> pd.DataFrame:
    return make_registry()


@pytest.fixture(scope="module")
def data(registry: pd.DataFrame) -> Dataset:
    return synthesize(registry, seed=1, hidden=40, no_npi=30, pairs=60)


def index(frame: pd.DataFrame, column: str) -> dict[str, dict[str, str]]:
    """The rows of ``frame`` by the value of ``column``."""
    return {row[column]: row for row in as_dicts(frame)[1]}


def ids(frame: pd.DataFrame) -> set[str]:
    return set(frame["record_id"].tolist())


def test_same_seed_gives_the_same_dataset(registry: pd.DataFrame) -> None:
    again = synthesize(registry, seed=1, hidden=40, no_npi=30, pairs=60)
    first = synthesize(registry, seed=1, hidden=40, no_npi=30, pairs=60)
    assert first.source_records.equals(again.source_records)
    assert first.labelled_pairs.equals(again.labelled_pairs)
    other = synthesize(registry, seed=2, hidden=40, no_npi=30, pairs=60)
    assert not first.source_records.equals(other.source_records)


def test_tables_have_the_expected_columns(data: Dataset) -> None:
    assert list(data.source_records.columns) == SOURCE_COLUMNS
    assert list(data.hidden_npi_test.columns) == SOURCE_COLUMNS
    assert list(data.no_npi_test.columns) == SOURCE_COLUMNS
    assert list(data.answer_key.columns) == ANSWER_KEY_COLUMNS
    assert list(data.pool_truth.columns) == ANSWER_KEY_COLUMNS
    assert list(data.labelled_pairs.columns) == PAIR_COLUMNS
    assert list(data.npi_registry.columns) == REGISTRY_COLUMNS


def test_registry_is_passed_through_unchanged(
    registry: pd.DataFrame, data: Dataset
) -> None:
    assert data.npi_registry.equals(registry)


def test_test_records_are_held_out_of_the_pool(data: Dataset) -> None:
    pool, hidden, nonpi = (
        ids(data.source_records),
        ids(data.hidden_npi_test),
        ids(data.no_npi_test),
    )
    assert len(hidden) == 40
    assert len(nonpi) == 30
    assert not pool & hidden
    assert not pool & nonpi
    assert not hidden & nonpi
    assert ids(data.answer_key) == hidden | nonpi
    assert ids(data.pool_truth) == pool


def test_hidden_records_have_no_npi_but_a_valid_twin_in_the_pool(
    data: Dataset,
) -> None:
    assert set(data.hidden_npi_test["npi"]) == {""}
    key = index(data.answer_key, "record_id")
    valid_twins = {
        row["true_provider_id"]
        for row in as_dicts(data.pool_truth)[1]
        if row["npi_status"] == "valid"
    }
    for record_id in data.hidden_npi_test["record_id"].tolist():
        assert key[record_id]["npi_status"] == "valid"
        assert key[record_id]["true_provider_id"] in valid_twins


def test_no_npi_records_are_missing_or_invalid(data: Dataset) -> None:
    key = index(data.answer_key, "record_id")
    for row in as_dicts(data.no_npi_test)[1]:
        status = key[row["record_id"]]["npi_status"]
        assert status in {"missing", "invalid_checksum"}
        assert row["npi"] == "" or not is_valid_npi(row["npi"])


def test_every_true_npi_is_in_the_registry(
    registry: pd.DataFrame, data: Dataset
) -> None:
    known = set(registry["npi"].tolist())
    assert set(data.answer_key["true_npi"]) <= known
    assert set(data.pool_truth["true_npi"]) <= known


def test_the_pool_has_each_kind_of_npi_status(data: Dataset) -> None:
    truth = index(data.pool_truth, "record_id")
    pool = data.source_records
    seen = {"valid": 0, "invalid_checksum": 0, "missing": 0, "wrong_owner": 0}
    for row in as_dicts(pool)[1]:
        status = truth[row["record_id"]]["npi_status"]
        seen[status] += 1
        true_npi = truth[row["record_id"]]["true_npi"]
        if status == "valid":
            assert row["npi"] == true_npi
        elif status == "wrong_owner":
            assert is_valid_npi(row["npi"])
            assert row["npi"] != true_npi
        elif status == "invalid_checksum":
            assert row["npi"]
            assert not is_valid_npi(row["npi"])
        else:
            assert row["npi"] == ""
    assert all(count > 0 for count in seen.values()), seen


def test_best_tier_copies_the_registry_name_exactly(
    registry: pd.DataFrame, data: Dataset
) -> None:
    by_npi = index(registry, "npi")
    truth = index(data.pool_truth, "record_id")
    checked = 0
    for row in as_dicts(data.source_records)[1]:
        if row["quality_tier"] != "A":
            continue
        if truth[row["record_id"]]["case_type"] == "name_change":
            continue
        npi = truth[row["record_id"]]["true_npi"]
        assert row["first_name"] == by_npi[npi]["first_name"]
        checked += 1
    assert checked > 0


def test_messy_tiers_change_some_fields(registry: pd.DataFrame, data: Dataset) -> None:
    by_npi = index(registry, "npi")
    truth = index(data.pool_truth, "record_id")
    changed = 0
    for row in as_dicts(data.source_records)[1]:
        if row["quality_tier"] != "C":
            continue
        npi = truth[row["record_id"]]["true_npi"]
        if row["first_name"] != by_npi[npi]["first_name"]:
            changed += 1
    assert changed > 0


def test_some_registry_providers_have_no_records(
    registry: pd.DataFrame, data: Dataset
) -> None:
    with_records = set(data.pool_truth["true_npi"]) | set(data.answer_key["true_npi"])
    assert 0 < len(with_records) < len(registry)


def test_movers_and_name_changes_appear_in_the_truth(
    registry: pd.DataFrame, data: Dataset
) -> None:
    cases = set(data.pool_truth["case_type"])
    wanted = {"moved", "name_change", "group_practice", "same_name_diff_person"}
    assert wanted <= cases
    by_npi = index(registry, "npi")
    truth = index(data.pool_truth, "record_id")
    moved_elsewhere = 0
    for row in as_dicts(data.source_records)[1]:
        npi = truth[row["record_id"]]["true_npi"]
        if (
            truth[row["record_id"]]["case_type"] == "moved"
            and row["zip"][:5] != by_npi[npi]["zip"]
        ):
            moved_elsewhere += 1
    assert moved_elsewhere > 0


def test_labelled_pairs_agree_with_the_truth(data: Dataset) -> None:
    pairs = data.labelled_pairs
    truth = index(data.pool_truth, "record_id")
    assert 0 < len(pairs) <= 60
    assert set(pairs["label"]) == {"match", "non_match"}
    assert set(pairs["pair_id"]) == {f"X{i + 1:04d}" for i in range(len(pairs))}
    for row in as_dicts(pairs)[1]:
        a, b = truth[row["record_id_a"]], truth[row["record_id_b"]]
        same = a["true_provider_id"] == b["true_provider_id"]
        assert (row["label"] == "match") is same
        assert row["record_id_a"] != row["record_id_b"]


def test_pairs_use_only_pool_records(data: Dataset) -> None:
    used = set(data.labelled_pairs["record_id_a"]) | set(
        data.labelled_pairs["record_id_b"]
    )
    assert used <= ids(data.source_records)


def test_requested_sizes_are_capped_by_what_exists() -> None:
    small = synthesize(make_registry(12), seed=3, hidden=400, no_npi=300, pairs=500)
    assert len(small.hidden_npi_test) < 400
    assert len(small.no_npi_test) < 300
    assert len(small.labelled_pairs) < 500
    assert len(small.source_records) > 0


def test_written_files_load_like_the_original_data(
    data: Dataset, tmp_path: Path
) -> None:
    write_dataset(data, tmp_path)
    names = {p.name for p in tmp_path.iterdir()}
    assert names == {
        "npi_registry.csv",
        "source_records.csv",
        "hidden_npi_test.csv",
        "no_npi_test.csv",
        "answer_key.csv",
        "pool_truth.csv",
        "labelled_pairs.csv",
    }
    loaded = load_data_dir(tmp_path)
    assert len(loaded["source_records"]) == len(data.source_records)


def test_an_empty_registry_is_an_error() -> None:
    with pytest.raises(SynthError, match="empty"):
        synthesize(make_registry(0), seed=0)


def test_missing_registry_columns_are_named() -> None:
    kept = [c for c in REGISTRY_COLUMNS if c not in {"phone", "zip"}]
    rows = as_dicts(make_registry(10))[1]
    broken = rows_to_frame(kept, [{c: r[c] for c in kept} for r in rows])
    with pytest.raises(SynthError, match=r"phone, zip|zip, phone"):
        synthesize(broken, seed=0)


def statuses(data: Dataset) -> set[str]:
    """Every NPI status in the pool and the test sets."""
    return set(data.pool_truth["npi_status"]) | set(data.answer_key["npi_status"])


def test_noise_levels_turn_movers_and_name_changes_off(registry: pd.DataFrame) -> None:
    noise = NoiseLevels(mover_share=0.0, name_change_share=0.0)
    cases = set(synthesize(registry, seed=1, noise=noise).pool_truth["case_type"])
    assert not cases & {"moved", "name_change"}


def test_noise_levels_can_remove_every_npi(registry: pd.DataFrame) -> None:
    noise = NoiseLevels(npi_present={"A": 0.0, "B": 0.0, "C": 0.0})
    found = statuses(synthesize(registry, seed=1, hidden=0, noise=noise))
    assert found <= {"missing", "invalid_checksum"}


def test_noise_levels_can_make_every_npi_valid(registry: pd.DataFrame) -> None:
    noise = NoiseLevels(
        npi_present={"A": 1.0, "B": 1.0, "C": 1.0}, wrong_owner_share=0.0
    )
    assert statuses(synthesize(registry, seed=1, noise=noise)) == {"valid"}


def test_noise_levels_set_how_many_records_a_provider_gets(
    registry: pd.DataFrame,
) -> None:
    noise = NoiseLevels(record_counts=(2,), record_weights=(1.0,))
    data = synthesize(registry, seed=1, hidden=0, no_npi=0, noise=noise)
    per_provider = data.pool_truth["true_provider_id"].value_counts()
    assert set(per_provider.tolist()) == {2}


def test_noise_levels_reject_impossible_values() -> None:
    with pytest.raises(SynthError, match="mover_share"):
        NoiseLevels(mover_share=1.5)
    with pytest.raises(SynthError, match="record_weights"):
        NoiseLevels(record_counts=(1, 2), record_weights=(1.0,))
    with pytest.raises(SynthError, match="npi_present"):
        NoiseLevels(npi_present={"A": 0.9})


def test_all_modules_share_one_schema() -> None:
    assert [*COLUMNS, "status"] == schema.REGISTRY_COLUMNS  # NOSONAR
    assert synth.SOURCE_COLUMNS is schema.SOURCE_COLUMNS


@pytest.mark.parametrize(
    "options",
    [
        {"coverage": 0.0},
        {"coverage": -0.1},
        {"coverage": 1.5},
        {"hidden": -1},
        {"no_npi": -1},
        {"pairs": -1},
    ],
)
def test_nonsense_sizes_are_a_plain_error_not_a_traceback(
    options: dict[str, float],
) -> None:
    with pytest.raises(SynthError, match=next(iter(options))):
        synthesize(make_registry(60), seed=1, **options)  # type: ignore[arg-type]


def _all_dates(data: Dataset) -> list[str]:
    tables = (data.source_records, data.hidden_npi_test, data.no_npi_test)
    return [d for table in tables for d in table["source_date"].tolist()]


def test_no_record_is_dated_after_the_default_as_of_date() -> None:
    data = synthesize(make_registry(2000), seed=4, hidden=100, no_npi=100, pairs=10)
    dates = _all_dates(data)
    assert max(dates) <= DEFAULT_AS_OF.isoformat()
    assert min(dates) >= "2021-01-01"


def test_a_custom_as_of_date_caps_every_record() -> None:
    noise = NoiseLevels(as_of=date(2022, 6, 30))
    data = synthesize(make_registry(2000), seed=4, noise=noise, hidden=50, no_npi=50)
    dates = _all_dates(data)
    assert max(dates) <= "2022-06-30"
    assert min(dates) >= "2021-01-01"


def test_the_as_of_date_changes_only_the_dates() -> None:
    registry = make_registry(300)
    late = synthesize(registry, seed=5, hidden=20, no_npi=20, pairs=10)
    early = synthesize(
        registry,
        seed=5,
        hidden=20,
        no_npi=20,
        pairs=10,
        noise=NoiseLevels(as_of=date(2022, 6, 30)),
    )

    def undated(table: pd.DataFrame) -> list[dict[str, str]]:
        _, rows = as_dicts(table)
        return [{k: v for k, v in r.items() if k != "source_date"} for r in rows]

    assert undated(late.source_records) == undated(early.source_records)
    assert late.answer_key.equals(early.answer_key)


def test_an_as_of_date_before_the_first_record_year_is_refused() -> None:
    with pytest.raises(SynthError, match="as_of"):
        NoiseLevels(as_of=date(2020, 12, 31))
