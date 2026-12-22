"""Tests for reading a real provider extract under the client's own column names."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from factories import make_npi, make_registry

from npifinder import cli, datacli
from npifinder.extract import (
    ExtractError,
    build_extract_dataset,
    clean_npi,
    read_mapping,
    standardize,
)
from npifinder.pipeline import read_csv
from npifinder.schema import ANSWER_KEY_COLUMNS, SOURCE_COLUMNS
from npifinder.stress import as_dicts

MAPPING = {
    "ProviderNPI": "npi",
    "FirstName": "first_name",
    "LastName": "last_name",
    "Addr1": "address",
    "Zip5": "zip",
    "Src": "source_system",
}


def extract_frame(
    npis: list[str], *, without: str = "", ids: list[str] | None = None
) -> pd.DataFrame:
    """An extract in made-up client column names, one row per NPI value."""
    n = len(npis)
    columns: dict[str, list[str]] = {
        "ProviderNPI": npis,
        "FirstName": [f"First{i}" for i in range(n)],
        "LastName": [f"Last{i}" for i in range(n)],
        "Addr1": ["1 Main St"] * n,
        "Zip5": ["75001"] * n,
        "Src": ["DB1"] * n,
    }
    if ids is not None:
        columns["Id"] = ids
    columns.pop(without, None)
    return pd.DataFrame(columns)


def test_clean_npi_keeps_digits_and_drops_spreadsheet_noise() -> None:
    assert clean_npi(" 1234567893.0 ") == "1234567893"
    assert clean_npi("123-456-7893") == "1234567893"
    assert clean_npi("N/A") == ""


def test_standardize_renames_fills_and_numbers_the_records() -> None:
    out = standardize(extract_frame(["1234567893", ""]), MAPPING)
    assert list(out.columns) == SOURCE_COLUMNS
    assert out["last_name"].tolist() == ["Last0", "Last1"]
    assert out["record_id"].tolist() == ["E000000001", "E000000002"]
    assert out["middle_name"].tolist() == ["", ""]
    assert out["source_system"].tolist() == ["DB1", "DB1"]


def test_standardize_without_a_mapping_uses_the_columns_as_they_are() -> None:
    frame = pd.DataFrame(
        {"npi": ["1234567893"], "first_name": ["A"], "last_name": ["B"]}
    )
    out = standardize(frame, {})
    assert out["npi"].tolist() == ["1234567893"]
    assert out["source_system"].tolist() == ["EXTRACT"]


def test_a_mapped_column_missing_from_the_extract_is_named() -> None:
    with pytest.raises(ExtractError, match="Nope"):
        standardize(extract_frame(["1234567893"]), {**MAPPING, "Nope": "city"})


def test_a_mapping_to_an_unknown_column_is_refused() -> None:
    with pytest.raises(ExtractError, match="not_a_column"):
        standardize(extract_frame(["1234567893"]), {"FirstName": "not_a_column"})


def test_two_columns_mapped_to_one_target_are_refused() -> None:
    with pytest.raises(ExtractError, match="last_name"):
        standardize(
            extract_frame(["1234567893"]),
            {"LastName": "last_name", "FirstName": "last_name"},
        )


def test_a_required_column_that_is_not_supplied_is_named() -> None:
    frame = extract_frame(["1234567893"], without="LastName")
    with pytest.raises(ExtractError, match="last_name"):
        standardize(frame, {k: v for k, v in MAPPING.items() if k != "LastName"})


def test_repeated_record_ids_are_refused() -> None:
    frame = extract_frame(["1234567893", ""], ids=["A", "A"])
    with pytest.raises(ExtractError, match="record_id"):
        standardize(frame, {**MAPPING, "Id": "record_id"})


def test_read_mapping_reads_a_json_object(tmp_path: Path) -> None:
    path = tmp_path / "map.json"
    path.write_text(json.dumps(MAPPING), encoding="utf-8")
    assert read_mapping(path) == MAPPING
    path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ExtractError, match="object"):
        read_mapping(path)


@pytest.fixture
def registry() -> pd.DataFrame:
    return make_registry(40)


def real_records(registry: pd.DataFrame) -> pd.DataFrame:
    """Records for 30 registry NPIs, plus a blank, a bad one and an unknown NPI."""
    npis = registry["npi"].tolist()[:30]
    npis += ["", "1234567894", make_npi(99999999)]
    return standardize(extract_frame(npis), MAPPING)


def test_only_records_with_an_npi_in_the_registry_are_held_out(
    registry: pd.DataFrame,
) -> None:
    records = real_records(registry)
    data = build_extract_dataset(records, registry, hidden=10, seed=1)
    _, held = as_dicts(data.hidden_npi_test)
    _, key = as_dicts(data.answer_key)
    _, original = as_dicts(records)
    wanted = {r["record_id"]: r["npi"] for r in original}
    assert len(held) == 10
    assert all(r["npi"] == "" for r in held)
    assert {r["record_id"] for r in held} == {r["record_id"] for r in key}
    assert all(r["true_npi"] == wanted[r["record_id"]] for r in key)
    assert {r["npi_status"] for r in key} == {"valid"}
    _, pool = as_dicts(data.source_records)
    assert not {r["record_id"] for r in held} & {r["record_id"] for r in pool}


def test_the_pool_keeps_every_other_record_with_its_status(
    registry: pd.DataFrame,
) -> None:
    data = build_extract_dataset(real_records(registry), registry, hidden=10, seed=1)
    assert len(data.source_records) == 33 - 10
    statuses = data.pool_truth["npi_status"].value_counts().to_dict()
    assert statuses == {
        "valid": 20,
        "missing": 1,
        "invalid_checksum": 1,
        "not_in_registry": 1,
    }
    assert list(data.pool_truth.columns) == ANSWER_KEY_COLUMNS
    _, truth = as_dicts(data.pool_truth)
    assert all(r["true_npi"] == "" for r in truth if r["npi_status"] != "valid")


def test_at_most_half_of_the_qualifying_records_are_held_out(
    registry: pd.DataFrame,
) -> None:
    data = build_extract_dataset(real_records(registry), registry, hidden=400, seed=1)
    assert len(data.hidden_npi_test) == 15


def test_the_same_seed_holds_out_the_same_records(registry: pd.DataFrame) -> None:
    records = real_records(registry)
    one = build_extract_dataset(records, registry, hidden=8, seed=3)
    two = build_extract_dataset(records, registry, hidden=8, seed=3)
    other = build_extract_dataset(records, registry, hidden=8, seed=4)
    assert one.hidden_npi_test.equals(two.hidden_npi_test)
    assert not one.hidden_npi_test.equals(other.hidden_npi_test)


def test_a_deactivated_registry_npi_is_marked_in_the_answer_key(
    registry: pd.DataFrame,
) -> None:
    data = build_extract_dataset(real_records(registry), registry, hidden=15, seed=1)
    _, registry_rows = as_dicts(registry)
    status = {r["npi"]: r["status"] for r in registry_rows}
    _, key = as_dicts(data.answer_key)
    flags = {r["true_npi_deactivated"] for r in key}
    assert flags <= {"True", "False"}
    assert all(
        r["true_npi_deactivated"] == str(status[r["true_npi"]] == "deactivated")
        for r in key
    )


def test_there_is_no_no_npi_test_because_real_records_have_no_answer(
    registry: pd.DataFrame,
) -> None:
    data = build_extract_dataset(real_records(registry), registry, hidden=5, seed=1)
    assert data.no_npi_test.empty
    assert list(data.no_npi_test.columns) == SOURCE_COLUMNS
    assert data.labelled_pairs.empty


def test_extract_command_writes_a_data_directory_the_matcher_can_read(
    tmp_path: Path, registry: pd.DataFrame, capsys: pytest.CaptureFixture[str]
) -> None:
    npis = [*registry["npi"].tolist()[:30], ""]
    source = tmp_path / "perspecta.csv"
    extract_frame(npis).to_csv(source, index=False)
    registry_path = tmp_path / "registry.csv"
    registry.to_csv(registry_path, index=False)
    mapping = tmp_path / "map.json"
    mapping.write_text(json.dumps(MAPPING), encoding="utf-8")
    out = tmp_path / "data"
    datacli.main(
        [
            *["extract", str(source), str(registry_path), str(out)],
            *["--mapping", str(mapping), "--hidden", "10"],
        ]
    )
    text = capsys.readouterr().out
    assert "10 held out" in text
    assert len(read_csv(out / "hidden_npi_test.csv")) == 10
    cli.main(["--data-dir", str(out), "--approaches", "ensemble-plus"])
    report = capsys.readouterr().out
    assert "ensemble-plus on hidden_npi" in report
    assert "no_npi: no records" in report


def test_extract_command_names_a_missing_column_plainly(
    tmp_path: Path, registry: pd.DataFrame
) -> None:
    source = tmp_path / "p.csv"
    extract_frame(["1234567893"]).to_csv(source, index=False)
    registry_path = tmp_path / "registry.csv"
    registry.to_csv(registry_path, index=False)
    mapping = tmp_path / "map.json"
    mapping.write_text(json.dumps({"Nope": "city"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="Nope"):
        datacli.main(
            [
                *["extract", str(source), str(registry_path), str(tmp_path / "o")],
                *["--mapping", str(mapping)],
            ]
        )
