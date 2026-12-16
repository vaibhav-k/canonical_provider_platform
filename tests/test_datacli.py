"""Tests for the command that prepares registry and source-record files."""

from __future__ import annotations

from pathlib import Path

import pytest
from factories import make_npi, make_registry
from test_nppes import NPI_A, NPI_B, person, write_nppes

from npifinder import datacli
from npifinder.pipeline import load_data_dir, read_csv


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    """Run the data command and return what it printed."""
    datacli.main(list(argv))
    return capsys.readouterr().out


def test_nppes_command_writes_a_registry_csv(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = write_nppes(
        tmp_path / "npidata_pfile_20050523-20261108.csv",
        [person(), person(NPI=NPI_B, **{"Provider First Name": "ANA"})],
    )
    out = tmp_path / "registry.csv"
    text = run(capsys, "nppes", str(source), str(out))
    assert "2 providers" in text
    registry = read_csv(out)
    assert set(registry["npi"]) == {NPI_A, NPI_B}


def test_nppes_command_filters_and_maps_specialties(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other_state = person(
        NPI=NPI_B,
        **{"Provider Business Practice Location Address State Name": "OH"},
    )
    source = write_nppes(tmp_path / "n.csv", [person(), other_state])
    taxonomy = tmp_path / "taxonomy.csv"
    taxonomy.write_text("code,specialty\n207RC0000X,Cardiology\n", encoding="utf-8")
    out = tmp_path / "registry.csv"
    run(
        capsys,
        "nppes",
        str(source),
        str(out),
        "--states",
        "TX",
        "--taxonomy-map",
        str(taxonomy),
    )
    registry = read_csv(out)
    assert registry["npi"].tolist() == [NPI_A]
    assert registry["specialty"].tolist() == ["Cardiology"]


def test_synth_command_writes_the_data_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    registry = tmp_path / "npi_registry.csv"
    make_registry(200).to_csv(registry, index=False)
    out = tmp_path / "data"
    text = run(
        capsys,
        "synth",
        str(registry),
        str(out),
        "--seed",
        "4",
        "--hidden",
        "20",
        "--no-npi",
        "15",
        "--pairs",
        "30",
    )
    assert "hidden-NPI test" in text
    loaded = load_data_dir(out)
    assert len(loaded["source_records"]) > 0
    assert len(read_csv(out / "hidden_npi_test.csv")) == 20


def test_a_missing_file_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match=r"nothing\.csv"):
        datacli.main(["nppes", str(tmp_path / "nothing.csv"), str(tmp_path / "o.csv")])


def test_a_bad_registry_is_a_clear_error(tmp_path: Path) -> None:
    empty = tmp_path / "registry.csv"
    make_registry(0).to_csv(empty, index=False)
    with pytest.raises(SystemExit, match="empty"):
        datacli.main(["synth", str(empty), str(tmp_path / "data")])


def test_a_file_that_is_not_nppes_names_the_missing_columns(tmp_path: Path) -> None:
    junk = tmp_path / "junk.csv"
    junk.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="lacks column"):
        datacli.main(["nppes", str(junk), str(tmp_path / "o.csv")])


def test_a_bad_fraction_exits_with_a_message(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="fraction"):
        datacli.main(
            [
                "nppes",
                str(tmp_path / "a.csv"),
                str(tmp_path / "b.csv"),
                "--fraction",
                "2",
            ]
        )


def test_build_command_writes_a_data_directory_from_nppes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [
        person(NPI=npi, **{"Provider First Name": name})
        for npi, name in zip(
            [make_npi(n) for n in range(300, 330)],
            [f"NAME{i}" for i in range(30)],
            strict=True,
        )
    ]
    source = write_nppes(tmp_path / "npidata_pfile_x.csv", rows)
    out = tmp_path / "data"
    text = run(
        capsys,
        "build",
        str(source),
        str(out),
        "--fraction",
        "1",
        "--hidden",
        "3",
        "--no-npi",
        "3",
        "--pairs",
        "20",
    )
    assert "30 registry rows" in text
    assert len(load_data_dir(out)["npi_registry"]) == 30


def test_build_uses_the_bundled_taxonomy_list_unless_told_otherwise(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = write_nppes(tmp_path / "n.csv", [person()])
    out = tmp_path / "data"
    run(
        capsys,
        *("build", str(source), str(out)),
        *("--fraction", "1", "--hidden", "0", "--no-npi", "0"),
    )
    assert datacli.DEFAULT_TAXONOMY.name == "nucc_taxonomy_26_1.csv"
    assert datacli.DEFAULT_TAXONOMY.is_file()
    registry = read_csv(out / "npi_registry.csv")
    assert not registry["specialty"].str.fullmatch("[0-9]{3}[0-9A-Z]{6}X").any()
