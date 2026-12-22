"""Reading the CMS clinician file and scoring matches with its NPI hidden."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from npifinder.canonical import cli, dac
from npifinder.schema import REGISTRY_COLUMNS
from npifinder.stress import as_dicts, rows_to_frame

HEADER = (
    "NPI,Provider Last Name,Provider First Name,Provider Middle Name,suff,Cred,"
    "pri_spec,adr_ln_1,adr_ln_2,City/Town,State,ZIP Code,Telephone Number\n"
)
ADA = "1234567893"
BEN = "1245319599"


def _file(tmp_path: Path, *lines: str) -> Path:
    path = tmp_path / "dac.csv"
    path.write_text(HEADER + "".join(f"{line}\n" for line in lines), encoding="utf-8")
    return path


def _line(npi: str, first: str, last: str, state: str = "TX") -> str:
    return (
        f"{npi},{last},{first},,,MD,FAMILY PRACTICE,100 MAIN ST,STE 2,AUSTIN,"
        f"{state},787011234,5125550100"
    )


def _registry(*people: tuple[str, str, str]) -> pd.DataFrame:
    rows = [
        dict.fromkeys(REGISTRY_COLUMNS, "")
        | {
            "npi": npi,
            "first_name": first,
            "last_name": last,
            "specialty": "Family Medicine",
            "practice_address": "100 Main St",
            "practice_suite": "Ste 2",
            "city": "Austin",
            "state": "TX",
            "zip": "78701",
            "phone": "512-555-0100",
            "status": "active",
        }
        for npi, first, last in people
    ]
    return rows_to_frame(REGISTRY_COLUMNS, rows)


def test_reads_one_record_per_clinician_and_place_without_the_npi(
    tmp_path: Path,
) -> None:
    line = _line(ADA, "ADA", "LOVELACE")
    records, truth = dac.read_dac(_file(tmp_path, line, line), states=("TX",))

    (row,) = as_dicts(records)[1]
    assert row["npi"] == ""
    assert (row["first_name"], row["city"], row["zip"]) == ("Ada", "Austin", "78701")
    assert (row["phone"], row["specialty"]) == ("512-555-0100", "Family Medicine")
    assert truth == {row["record_id"]: ADA}


def test_keeps_only_the_asked_states(tmp_path: Path) -> None:
    path = _file(tmp_path, _line(ADA, "ADA", "LOVELACE", "NY"))
    records, truth = dac.read_dac(path, states=("TX",))
    assert records.empty
    assert truth == {}


def test_an_unknown_specialty_is_left_blank() -> None:
    assert dac.specialty("SOMETHING NEW") == ""
    assert dac.specialty("NURSE PRACTITIONER") == "Nurse Practitioner"


def test_names_the_columns_a_file_lacks(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("NPI,State\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Provider Last Name"):
        dac.read_dac(path)


def test_the_sample_is_by_clinician_and_repeatable(tmp_path: Path) -> None:
    path = _file(tmp_path, _line(ADA, "ADA", "LOVELACE"), _line(BEN, "BEN", "CARSON"))
    first = dac.read_dac(path, clinicians=1)[1]
    assert len(set(first.values())) == 1
    assert dac.read_dac(path, clinicians=1)[1] == first


def test_score_counts_right_wrong_and_unmatched() -> None:
    matches = rows_to_frame(
        ["record_id", "npi", "outcome"],
        [
            {"record_id": "a", "npi": ADA, "outcome": "match"},
            {"record_id": "b", "npi": ADA, "outcome": "match"},
            {"record_id": "c", "npi": "", "outcome": "needs_review"},
            {"record_id": "d", "npi": "", "outcome": "clustered"},
        ],
    )
    truth = {"a": ADA, "b": BEN, "c": BEN, "d": "1000000004"}

    figures = dac.score(matches, truth, _registry((ADA, "Ada", "A"), (BEN, "B", "B")))

    assert figures == {
        "records": 4,
        "npi_not_in_registry": 1,
        "matched_right": 1,
        "matched_wrong": 1,
        "needs_review": 1,
        "not_matched": 1,
        "precision": 0.5,
        "recall": 0.3333,
    }


def test_the_command_writes_matches_and_the_score(tmp_path: Path) -> None:
    registry = tmp_path / "nppes.csv"
    _registry((ADA, "Ada", "Lovelace"), (BEN, "Ben", "Carson")).to_csv(
        registry, index=False
    )
    out = tmp_path / "out"
    code = cli.main(
        [
            "dac",
            "--file",
            str(_file(tmp_path, _line(ADA, "ADA", "LOVELACE"))),
            "--registry",
            str(registry),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert '"matched_right": 1' in (out / "score.json").read_text(encoding="utf-8")
    assert (out / "matches.csv").is_file()
    assert (out / "truth.csv").is_file()
