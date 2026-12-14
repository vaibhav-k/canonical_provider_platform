"""
Normalisation of names, addresses and phone numbers into comparable form.

Source systems write the same provider many ways ("Bob" and "Robert", "12 OAK ST." and
"12 Oak Street", "(214) 555-0101" and "214-555-0101"). Everything downstream compares
text for similarity, so each field is first reduced to one agreed form. ``prepare`` is
the entry point; the ``norm_*`` functions are its building blocks.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

# Common English nicknames mapped to a canonical first name. Extend as needed.
NICKNAMES = {
    "bob": "robert",
    "rob": "robert",
    "bobby": "robert",
    "bill": "william",
    "will": "william",
    "jim": "james",
    "jimmy": "james",
    "liz": "elizabeth",
    "beth": "elizabeth",
    "kate": "katherine",
    "kathy": "katherine",
    "mike": "michael",
    "rick": "richard",
    "dick": "richard",
    "jen": "jennifer",
    "jenny": "jennifer",
    "peggy": "margaret",
    "maggie": "margaret",
    "tom": "thomas",
    "chris": "christopher",
    "pat": "patricia",
    "patty": "patricia",
    "joe": "joseph",
    "dan": "daniel",
    "sue": "susan",
    "tony": "anthony",
    "deb": "deborah",
    "steve": "steven",
    "dave": "david",
    "em": "emily",
    "andy": "andrew",
    "sam": "samuel",
}
# Long street-type words mapped to the short form used after normalising.
STREET_ABBREVIATIONS = {
    "street": "st",
    "avenue": "ave",
    "boulevard": "blvd",
    "drive": "dr",
    "road": "rd",
    "parkway": "pkwy",
}

Row = dict[str, str]  # one normalised record, keyed by field name

_NOT_LETTER = re.compile(r"[^a-z]")
_NOT_ALNUM_SPACE = re.compile(r"[^a-z0-9 ]")


def _text(value: object) -> str:
    """Return ``value`` as text, with ``None`` and NaN treated as empty."""
    return (
        ""
        if value is None or (isinstance(value, float) and pd.isna(value))
        else str(value)
    )


def norm_name(value: object) -> str:
    """Lower-case a name and keep letters only (drops spaces, dots and hyphens)."""
    return _NOT_LETTER.sub("", _text(value).lower())


def canonical_first(value: object) -> str:
    """
    Map known nicknames to a canonical first name.

    Names not in ``NICKNAMES`` are returned normalised but otherwise unchanged, e.g.
    ``"Bob"`` becomes ``"robert"`` and ``"Priya"`` becomes ``"priya"``.
    """
    name = norm_name(value)
    return NICKNAMES.get(name, name)


def norm_street(value: object) -> str:
    """
    Lower-case a street line and use standard abbreviations.

    ``"12 Oak Street"`` and ``"12 OAK ST."`` both become ``"12 oak st"``.
    """
    cleaned = _NOT_ALNUM_SPACE.sub(" ", _text(value).lower())
    return " ".join(STREET_ABBREVIATIONS.get(tok, tok) for tok in cleaned.split())


def street_number(street: str) -> str:
    """
    Leading house number of a normalised street line, or an empty string.

    Used so that two addresses with different house numbers are never treated as the
    same place, however alike the street names are.
    """
    first = street.split(" ", 1)[0] if street else ""
    return first if first.isdigit() else ""


def norm_phone(value: object) -> str:
    """
    Last ten digits of a phone number; empty unless there are at least ten.

    A number with fewer digits (for example a local ``555-0101``) is treated as
    missing rather than compared, because it cannot identify a line on its own.
    """
    digits = re.sub(r"\D", "", _text(value))
    return digits[-10:] if len(digits) >= 10 else ""


def norm_zip(value: object) -> str:
    """First five digits of a ZIP code; empty if there are fewer than five."""
    digits = re.sub(r"\D", "", _text(value))
    return digits[:5] if len(digits) >= 5 else ""


def prepare(df: pd.DataFrame, address_col: str = "address") -> list[Row]:
    """
    Turn a table of records into the normalised rows that the scorers compare.

    This is the single entry point to normalisation: the matchers, the scorers and the
    training-pair builders all work on its output, never on the raw table.

    Each returned row has these keys, all text:

    * ``record_id``, ``npi``: copied from the input (``npi`` stripped, not validated).
    * ``first_raw``: the first name as written, letters only (to spot an initial).
    * ``first``: the first name with nicknames mapped to the canonical name.
    * ``last``, ``suffix``: letters only, lower case.
    * ``middle``: the first letter of the middle name.
    * ``street``, ``number``: the normalised street line and its house number.
    * ``zip``, ``phone``: five-digit ZIP and ten-digit phone, or empty.
    * ``specialty``: lower case. ``state``: upper case.

    Args:
        df: Records with any of the columns ``record_id``, ``npi``, ``first_name``,
            ``middle_name``, ``last_name``, ``suffix``, ``zip``, ``phone``,
            ``specialty``, ``state`` and the address column. Missing columns and
            missing values are treated as empty, never as an error.
        address_col: Name of the street-address column. Source records use
            ``address``; a registry that calls it ``practice_address`` must be renamed
            first (see ``matchers.registry_reference``).

    Returns:
        One row per input row, in the same order.
    """
    rows: list[Row] = []
    columns = [str(c) for c in df.columns]
    records: list[list[Any]] = df.to_numpy(dtype=object).tolist()
    for values in records:
        row = dict(zip(columns, values, strict=True))
        street = norm_street(row.get(address_col))
        rows.append(
            {
                "record_id": _text(row.get("record_id")),
                "npi": _text(row.get("npi")).strip(),
                "first_raw": norm_name(row.get("first_name")),
                "first": canonical_first(row.get("first_name")),
                "last": norm_name(row.get("last_name")),
                "suffix": norm_name(row.get("suffix")),
                "middle": norm_name(row.get("middle_name"))[:1],
                "street": street,
                "number": street_number(street),
                "zip": norm_zip(row.get("zip")),
                "phone": norm_phone(row.get("phone")),
                "specialty": _text(row.get("specialty")).strip().lower(),
                "state": _text(row.get("state")).strip().upper(),
            }
        )
    return rows
