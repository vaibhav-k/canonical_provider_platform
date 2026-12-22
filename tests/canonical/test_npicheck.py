"""An NPI counts only when it is real, registered, active and names the same person."""

from __future__ import annotations

import pandas as pd
import pytest
from factories import INVALID_NPI, LOPEZ_NPI, VALID_NPI, registry

from canonical.registries import npi
from npifinder.canonical.npicheck import npi_status


def _status(number: str, first: str, last: str, reg: pd.DataFrame | None = None) -> str:
    records = pd.DataFrame(
        [{"npi": number, "first_name": first, "last_name": last, "address": ""}]
    )
    return str(npi_status(records, registry() if reg is None else reg).iloc[0])


@pytest.mark.parametrize(
    ("first", "last"),
    [
        ("Robert", "Patel"),
        ("Bob", "Patel"),
        ("Patel", "Robert"),
        ("R.", "Patel"),
        ("", "Patel"),
        ("", "Patel, Robert"),
    ],
)
def test_the_same_person_written_another_way_is_valid(first: str, last: str) -> None:
    assert _status(VALID_NPI, first, last) == "valid"


def test_a_blank_npi_is_missing() -> None:
    assert _status("  ", "Robert", "Patel") == "missing"


@pytest.mark.parametrize(
    ("number", "first", "last"),
    [
        (INVALID_NPI, "Robert", "Patel"),
        (npi(99), "Robert", "Patel"),
        (LOPEZ_NPI, "Robert", "Patel"),
        (VALID_NPI, "Susan", "Patel"),
    ],
)
def test_a_wrong_or_borrowed_npi_is_invalid(number: str, first: str, last: str) -> None:
    assert _status(number, first, last) == "invalid"


def test_a_deactivated_npi_is_invalid() -> None:
    gone = registry()
    gone["status"] = ["deactivated", "active", "active"]

    assert _status(VALID_NPI, "Robert", "Patel", gone) == "invalid"


def test_the_result_is_indexed_like_the_records() -> None:
    records = pd.DataFrame(
        {"npi": [""], "first_name": ["A"], "last_name": ["B"], "address": [""]},
        index=[7],
    )

    assert npi_status(records, registry()).index.tolist() == [7]
