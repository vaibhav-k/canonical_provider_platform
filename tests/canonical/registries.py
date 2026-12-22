"""A small registry across four states, with valid NPIs, for the canonical tests."""

from __future__ import annotations

from functools import cache

import pandas as pd

from npifinder.npi import is_valid_npi
from npifinder.schema import REGISTRY_COLUMNS

_FIRST = ("Robert", "Maria", "James", "Linda", "Wei", "Aisha", "Carlos", "Priya")
_LAST = ("Patel", "Lopez", "Nguyen", "Smith", "Okafor", "Garcia", "Chen", "Miller")
_SPECIALTY = ("Family Medicine", "Internal Medicine", "Podiatrist, Foot Surgery")
_SITES = (
    ("TX", "Dallas", "75001"),
    ("TX", "Austin", "78701"),
    ("TX", "Houston", "77002"),
    ("OK", "Tulsa", "74103"),
    ("AR", "Little Rock", "72201"),
    ("LA", "Shreveport", "71101"),
    ("LA", "Baton Rouge", "70801"),
)


def npi(number: int) -> str:
    """The ``number``-th valid NPI."""
    stem = f"1{number:08d}"
    return next(f"{stem}{d}" for d in range(10) if is_valid_npi(f"{stem}{d}"))


@cache
def _rows(size: int) -> tuple[tuple[str, ...], ...]:
    rows: list[tuple[str, ...]] = []
    for i in range(size):
        state, city, code = _SITES[i % len(_SITES)]
        values = {
            "npi": npi(i + 1),
            "first_name": _FIRST[i % len(_FIRST)],
            "last_name": f"{_LAST[(i // 8) % len(_LAST)]}{chr(97 + i % 26)}",
            "credential": "MD",
            "specialty": _SPECIALTY[i % len(_SPECIALTY)],
            "practice_address": f"{100 + i} Oak Street",
            "city": city,
            "state": state,
            "zip": code,
            "phone": f"214-555-{i:04d}",
            "status": "active",
        }
        rows.append(tuple(values.get(c, "") for c in REGISTRY_COLUMNS))
    return tuple(rows)


def big_registry(size: int = 280) -> pd.DataFrame:
    """A registry of ``size`` providers spread over TX, OK, AR and LA."""
    return pd.DataFrame(list(_rows(size)), columns=pd.Index(REGISTRY_COLUMNS))
