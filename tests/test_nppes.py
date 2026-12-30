"""Tests for reading the public NPPES download into the registry layout."""

from __future__ import annotations

import csv
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from pandas.io.parsers import TextFileReader

from npifinder.nppes import NppesError, read_nppes, save_nppes
from npifinder.pipeline import read_csv
from npifinder.stress import as_dicts

# Two real-format NPIs that pass the check digit (the second differs only in the body).
NPI_A = "1234567893"
NPI_B = "1000000004"
NPI_C = "1000000012"


def make_npi(body: int) -> str:
    """A well-formed NPI whose first nine digits are ``1`` and ``body`` (8 digits)."""
    digits = "80840" + f"1{body:08d}"
    total = 0
    for position, char in enumerate(reversed(digits)):
        digit = int(char) * (2 if position % 2 == 0 else 1)
        total += digit - 9 if digit > 9 else digit
    return f"1{body:08d}{(10 - total % 10) % 10}"


# The columns of the NPPES main file that the reader uses, plus two it ignores.
HEADER = [
    "NPI",
    "Entity Type Code",
    "Replacement NPI",
    "Provider Organization Name (Legal Business Name)",
    "Provider Last Name (Legal Name)",
    "Provider First Name",
    "Provider Middle Name",
    "Provider Name Suffix Text",
    "Provider Credential Text",
    "Provider First Line Business Practice Location Address",
    "Provider Second Line Business Practice Location Address",
    "Provider Business Practice Location Address City Name",
    "Provider Business Practice Location Address State Name",
    "Provider Business Practice Location Address Postal Code",
    "Provider Business Practice Location Address Telephone Number",
    "NPI Deactivation Date",
    "NPI Reactivation Date",
    "Healthcare Provider Taxonomy Code_1",
    "Provider Gender Code",
    "Provider Enumeration Date",
]


def person(**changes: str) -> dict[str, str]:
    """One individual provider in NPPES layout; keyword arguments override fields."""
    row = dict.fromkeys(HEADER, "")
    row.update(
        {
            "NPI": NPI_A,
            "Entity Type Code": "1",
            "Provider Last Name (Legal Name)": "PATEL",
            "Provider First Name": "ROBERT",
            "Provider Middle Name": "K",
            "Provider Name Suffix Text": "SR.",
            "Provider Credential Text": "M.D.",
            "Provider First Line Business Practice Location Address": "12 OAK ST",
            "Provider Second Line Business Practice Location Address": "STE 4",
            "Provider Business Practice Location Address City Name": "DALLAS",
            "Provider Business Practice Location Address State Name": "TX",
            "Provider Business Practice Location Address Postal Code": "750011234",
            "Provider Business Practice Location Address Telephone Number": (
                "2145550101"
            ),
            "Healthcare Provider Taxonomy Code_1": "207RC0000X",
            "Provider Gender Code": "M",
        }
    )
    row.update(changes)
    return row


def write_nppes(path: Path, rows: list[dict[str, str]]) -> Path:
    """Write ``rows`` as an NPPES main file (every cell quoted, as NPPES does)."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=HEADER, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_maps_and_cleans_one_provider(tmp_path: Path) -> None:
    path = write_nppes(tmp_path / "npidata_pfile_20050523-20261108.csv", [person()])
    registry = read_nppes(path)
    assert as_dicts(registry)[1] == [
        {
            "npi": NPI_A,
            "first_name": "Robert",
            "middle_name": "K",
            "last_name": "Patel",
            "suffix": "Sr.",
            "credential": "M.D.",
            "specialty": "207RC0000X",
            "practice_address": "12 Oak St",
            "practice_suite": "Ste 4",
            "city": "Dallas",
            "state": "TX",
            "zip": "75001",
            "phone": "214-555-0101",
            "status": "active",
        }
    ]


def test_skips_organizations_and_incomplete_or_foreign_rows(tmp_path: Path) -> None:
    state = "Provider Business Practice Location Address State Name"
    zip_col = "Provider Business Practice Location Address Postal Code"
    rows = [
        person(NPI=NPI_A),
        person(NPI=NPI_B, **{"Entity Type Code": "2"}),
        person(NPI="1234567894"),  # wrong check digit
        person(NPI=NPI_C, **{"Provider First Name": ""}),
        person(**{"Provider Last Name (Legal Name)": ""}),
        person(**{state: "ZZ"}),  # not a US state
        person(**{zip_col: "ABCDE"}),
        person(
            **{"Provider First Line Business Practice Location Address": ""},
        ),
    ]
    registry = read_nppes(write_nppes(tmp_path / "n.csv", rows))
    assert registry["npi"].tolist() == [NPI_A]


def test_deactivated_unless_reactivated(tmp_path: Path) -> None:
    rows = [
        person(NPI=NPI_A, **{"NPI Deactivation Date": "01/02/2020"}),
        person(
            NPI=NPI_B,
            **{
                "NPI Deactivation Date": "01/02/2020",
                "NPI Reactivation Date": "03/04/2021",
            },
        ),
        person(NPI=NPI_C),
    ]
    registry = read_nppes(write_nppes(tmp_path / "n.csv", rows))
    assert dict(zip(registry["npi"], registry["status"], strict=True)) == {
        NPI_A: "deactivated",
        NPI_B: "active",
        NPI_C: "active",
    }


def test_phone_and_zip_are_cleaned(tmp_path: Path) -> None:
    phone = "Provider Business Practice Location Address Telephone Number"
    zip_col = "Provider Business Practice Location Address Postal Code"
    rows = [
        person(NPI=NPI_A, **{phone: "214-555-0101", zip_col: "75001"}),
        person(NPI=NPI_B, **{phone: "555", zip_col: "750011234"}),
        person(NPI=NPI_C, **{phone: "", zip_col: "75001-1234"}),
    ]
    registry = read_nppes(write_nppes(tmp_path / "n.csv", rows))
    phones = dict(
        zip(registry["npi"].tolist(), registry["phone"].tolist(), strict=True)
    )
    assert phones == {NPI_A: "214-555-0101", NPI_B: "", NPI_C: ""}
    assert set(registry["zip"]) == {"75001"}


def test_states_filter_keeps_only_those_states(tmp_path: Path) -> None:
    state = "Provider Business Practice Location Address State Name"
    rows = [
        person(NPI=NPI_A, **{state: "TX"}),
        person(NPI=NPI_B, **{state: "OH"}),
        person(NPI=NPI_C, **{state: "GA"}),
    ]
    path = write_nppes(tmp_path / "n.csv", rows)
    registry = read_nppes(path, states=("OH", "GA"))
    assert sorted(registry["state"]) == ["GA", "OH"]


def test_taxonomy_map_turns_codes_into_names(tmp_path: Path) -> None:
    rows = [
        person(NPI=NPI_A, **{"Healthcare Provider Taxonomy Code_1": "207RC0000X"}),
        person(NPI=NPI_B, **{"Healthcare Provider Taxonomy Code_1": "XXXX"}),
    ]
    path = write_nppes(tmp_path / "n.csv", rows)
    registry = read_nppes(path, taxonomy_map={"207RC0000X": "Cardiology"})
    assert dict(zip(registry["npi"], registry["specialty"], strict=True)) == {
        NPI_A: "Cardiology",
        NPI_B: "XXXX",
    }


def test_reads_in_chunks_and_limits_rows(tmp_path: Path) -> None:
    npis = [make_npi(n) for n in range(5)]
    rows = [person(NPI=n) for n in npis]
    path = write_nppes(tmp_path / "n.csv", rows)
    everything = read_nppes(path, chunksize=2)
    assert everything["npi"].tolist() == npis
    assert read_nppes(path, chunksize=2, limit=3)["npi"].tolist() == npis[:3]


def test_a_read_stopped_by_the_limit_closes_the_pandas_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Left open, the reader fails the Python 3.10 run with a ``ResourceWarning``."""
    path = write_nppes(tmp_path / "n.csv", [person(NPI=make_npi(n)) for n in range(5)])
    closed: list[TextFileReader] = []
    real = TextFileReader.close

    def close(reader: TextFileReader) -> None:
        closed.append(reader)
        real(reader)

    monkeypatch.setattr(TextFileReader, "close", close)

    read_nppes(path, chunksize=2, limit=1)

    assert closed


def test_fraction_is_repeatable_and_uses_the_seed(tmp_path: Path) -> None:
    rows = [person(NPI=make_npi(n)) for n in range(400)]
    path = write_nppes(tmp_path / "n.csv", rows)
    once = read_nppes(path, fraction=0.5, seed=1, chunksize=100)
    again = read_nppes(path, fraction=0.5, seed=1, chunksize=100)
    other = read_nppes(path, fraction=0.5, seed=2, chunksize=100)
    pd.testing.assert_frame_equal(once, again)
    assert once["npi"].tolist() != other["npi"].tolist()
    assert 0 < len(once) < len(read_nppes(path))


def test_reads_the_data_file_out_of_a_download_zip(tmp_path: Path) -> None:
    data = write_nppes(tmp_path / "npidata_pfile_20050523-20261108.csv", [person()])
    header = tmp_path / "npidata_pfile_20050523-20261108_FileHeader.csv"
    header.write_text(",".join(HEADER) + "\n", encoding="utf-8")
    other = tmp_path / "othername_pfile_20050523-20261108.csv"
    other.write_text("NPI\n1\n", encoding="utf-8")
    archive = tmp_path / "NPPES_Data_Dissemination.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for name in (other, header, data):
            zf.write(name, name.name)
    assert read_nppes(archive)["npi"].tolist() == [NPI_A]


def test_zip_without_a_data_file_is_an_error(tmp_path: Path) -> None:
    archive = tmp_path / "x.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("readme.txt", "nothing here")
    with pytest.raises(NppesError, match="npidata_pfile"):
        read_nppes(archive)


def test_missing_columns_are_named_in_the_error(tmp_path: Path) -> None:
    path = tmp_path / "n.csv"
    path.write_text("NPI,Entity Type Code\n1234567893,1\n", encoding="utf-8")
    with pytest.raises(NppesError, match="Provider First Name"):
        read_nppes(path)


def test_result_round_trips_through_read_csv(tmp_path: Path) -> None:
    path = write_nppes(tmp_path / "n.csv", [person()])
    registry = read_nppes(path)
    out = tmp_path / "npi_registry.csv"
    registry.to_csv(out, index=False)
    pd.testing.assert_frame_equal(read_csv(out), registry)


def test_ordinals_stay_lower_case(tmp_path: Path) -> None:
    street = "Provider First Line Business Practice Location Address"
    path = write_nppes(tmp_path / "n.csv", [person(**{street: "221 2ND AVE"})])
    assert read_nppes(path)["practice_address"].tolist() == ["221 2nd Ave"]


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("fraction", 0.0),
        ("fraction", -0.5),
        ("fraction", 1.5),
        ("limit", 0),
        ("limit", -5),
    ],
)
def test_nonsense_sizes_are_refused_before_the_file_is_opened(
    tmp_path: Path, option: str, value: float
) -> None:
    with pytest.raises(NppesError, match=option):
        read_nppes(tmp_path / "missing.csv", **{option: value})  # type: ignore[arg-type]


def test_saving_in_chunks_writes_what_reading_then_saving_does(
    tmp_path: Path,
) -> None:
    rows = [person(), person(NPI=NPI_B), person(NPI=NPI_C)]
    source = write_nppes(tmp_path / "npidata_pfile_20050523-20261108.csv", rows)
    whole, chunked = tmp_path / "whole.csv", tmp_path / "chunked.csv"
    read_nppes(source).to_csv(whole, index=False)

    count = save_nppes(source, chunked, chunksize=1)

    assert count == 3
    assert chunked.read_bytes() == whole.read_bytes()


def test_saving_stops_at_the_limit(tmp_path: Path) -> None:
    rows = [person(), person(NPI=NPI_B), person(NPI=NPI_C)]
    source = write_nppes(tmp_path / "npidata_pfile_20050523-20261108.csv", rows)
    out = tmp_path / "registry.csv"

    assert save_nppes(source, out, limit=2, chunksize=1) == 2
    assert len(read_csv(out)) == 2


def test_saving_with_no_eligible_rows_still_writes_the_header(tmp_path: Path) -> None:
    source = write_nppes(tmp_path / "npidata_pfile_20050523-20261108.csv", [person()])
    out = tmp_path / "registry.csv"

    assert save_nppes(source, out, states=["GU"]) == 0
    assert out.read_text(encoding="utf-8").startswith("npi,first_name")
