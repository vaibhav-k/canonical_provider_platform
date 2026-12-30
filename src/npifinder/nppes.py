"""
Read the public NPPES download into the registry layout the matchers use.

NPPES is the CMS registry of every NPI. Its monthly download is one large CSV
(``npidata_pfile_*.csv``, inside a zip with a few other files). ``read_nppes`` streams
that file in chunks and returns only the individual providers that can serve as
registry rows, in the columns of ``npi_registry.csv``. Use ``states`` to keep the
three-state slice, and ``fraction`` or ``limit`` to take a sample, so a laptop never
has to hold the whole file.

Cleaning is light on purpose: names and addresses are title-cased, the ZIP is cut to
five digits, the phone is written ``NNN-NNN-NNNN``, and a provider is ``deactivated``
when it has a deactivation date and no later reactivation. Rows that cannot serve as a
reference (organizations, a bad check digit, no name, no US address) are dropped.
"""

from __future__ import annotations

import re
import zipfile
import zlib
from collections.abc import Collection, Generator, Mapping
from contextlib import closing, contextmanager
from pathlib import Path
from typing import IO

import pandas as pd

from .npi import is_valid_npi
from .schema import REGISTRY_COLUMNS

# The fifty states and DC; territories and military addresses are left out.
US_STATES = frozenset(
    [
        "AL",
        "AK",
        "AZ",
        "AR",
        "CA",
        "CO",
        "CT",
        "DE",
        "DC",
        "FL",
        "GA",
        "HI",
        "ID",
        "IL",
        "IN",
        "IA",
        "KS",
        "KY",
        "LA",
        "ME",
        "MD",
        "MA",
        "MI",
        "MN",
        "MS",
        "MO",
        "MT",
        "NE",
        "NV",
        "NH",
        "NJ",
        "NM",
        "NY",
        "NC",
        "ND",
        "OH",
        "OK",
        "OR",
        "PA",
        "RI",
        "SC",
        "SD",
        "TN",
        "TX",
        "UT",
        "VT",
        "VA",
        "WA",
        "WV",
        "WI",
        "WY",
    ]
)

# Registry column -> NPPES header, in the order of ``npi_registry.csv``.
_PREFIX = "Provider Business Practice Location Address"
COLUMNS: dict[str, str] = {
    "npi": "NPI",
    "first_name": "Provider First Name",
    "middle_name": "Provider Middle Name",
    "last_name": "Provider Last Name (Legal Name)",
    "suffix": "Provider Name Suffix Text",
    "credential": "Provider Credential Text",
    "specialty": "Healthcare Provider Taxonomy Code_1",
    "practice_address": "Provider First Line Business Practice Location Address",
    "practice_suite": "Provider Second Line Business Practice Location Address",
    "city": f"{_PREFIX} City Name",
    "state": f"{_PREFIX} State Name",
    "zip": f"{_PREFIX} Postal Code",
    "phone": f"{_PREFIX} Telephone Number",
}
_ENTITY = "Entity Type Code"
_DEACTIVATED = "NPI Deactivation Date"
_REACTIVATED = "NPI Reactivation Date"
_NEEDED = [*COLUMNS.values(), _ENTITY, _DEACTIVATED, _REACTIVATED]


_DATA_FILE = re.compile(r"(^|/)npidata_pfile_\d+-\d+\.csv$", re.IGNORECASE)
_ORDINAL = re.compile(r"(\d)(St|Nd|Rd|Th)\b")
_NON_DIGIT = re.compile(r"\D")

Row = dict[str, str]


class NppesError(ValueError):
    """The file is not a usable NPPES download."""


@contextmanager
def _open(path: Path) -> Generator[IO[bytes], None, None]:
    """Open the NPPES CSV, or the data file inside a download zip, as bytes."""
    if path.suffix.lower() != ".zip":
        with path.open("rb") as handle:
            yield handle
        return
    with zipfile.ZipFile(path) as archive:
        members = [n for n in archive.namelist() if _DATA_FILE.search(n)]
        if not members:
            raise NppesError(f"{path.name} has no npidata_pfile_*.csv inside")
        with archive.open(members[0]) as handle:
            yield handle


def _check_header(path: Path) -> None:
    """Raise ``NppesError`` naming every needed column the file does not have."""
    with _open(path) as handle:
        first = handle.readline().decode("utf-8-sig")
    present = {name.strip().strip('"') for name in first.strip().split(",")}
    missing = [name for name in _NEEDED if name not in present]
    if missing:
        raise NppesError(f"{path.name} lacks column(s): {', '.join(missing)}")


def _chunks(path: Path, chunksize: int) -> Generator[list[Row], None, None]:
    """Stream the needed columns of the file, a chunk of rows at a time, as text."""
    with (
        _open(path) as handle,
        closing(
            pd.read_csv(
                handle,
                usecols=_NEEDED,
                dtype=str,
                keep_default_na=False,
                chunksize=chunksize,
            )
        ) as reader,
    ):
        for chunk in reader:
            names = [str(c) for c in chunk.columns]
            values: list[list[str]] = chunk.to_numpy(dtype=object).tolist()
            yield [dict(zip(names, row, strict=True)) for row in values]


def title_case(text: str) -> str:
    """Title-case ``text``, keeping ordinals such as ``2nd`` lower-case."""
    return _ORDINAL.sub(lambda m: m[1] + m[2].lower(), text.strip().title())


def phone_number(text: str) -> str:
    """Write a ten-digit phone as ``NNN-NNN-NNNN``, anything else as empty."""
    digits = _NON_DIGIT.sub("", text)
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    if len(digits) != 10:
        return ""
    return f"{digits[:3]}-{digits[3:6]}-{digits[6:]}"


def zip5(text: str) -> str:
    """The first five digits of a ZIP, or empty if there are fewer than five."""
    digits = _NON_DIGIT.sub("", text)
    return digits[:5] if len(digits) >= 5 else ""


def _eligible(row: Row, states: Collection[str]) -> bool:
    """True when the row is an individual with a valid NPI, a name and a US address."""
    state = row[COLUMNS["state"]].strip().upper()
    return (
        row[_ENTITY].strip() == "1"
        and is_valid_npi(row[COLUMNS["npi"]])
        and bool(row[COLUMNS["first_name"]].strip())
        and bool(row[COLUMNS["last_name"]].strip())
        and bool(row[COLUMNS["practice_address"]].strip())
        and bool(row[COLUMNS["city"]].strip())
        and state in (states or US_STATES)
        and bool(zip5(row[COLUMNS["zip"]]))
    )


def _registry_row(row: Row, taxonomy_map: Mapping[str, str]) -> Row:
    """Write one eligible NPPES row in registry layout."""
    code = row[COLUMNS["specialty"]].strip()
    gone = row[_DEACTIVATED].strip() and not row[_REACTIVATED].strip()
    return {
        "npi": row[COLUMNS["npi"]].strip(),
        "first_name": title_case(row[COLUMNS["first_name"]]),
        "middle_name": title_case(row[COLUMNS["middle_name"]]),
        "last_name": title_case(row[COLUMNS["last_name"]]),
        "suffix": title_case(row[COLUMNS["suffix"]]),
        "credential": row[COLUMNS["credential"]].strip(),
        "specialty": taxonomy_map.get(code, code),
        "practice_address": title_case(row[COLUMNS["practice_address"]]),
        "practice_suite": title_case(row[COLUMNS["practice_suite"]]),
        "city": title_case(row[COLUMNS["city"]]),
        "state": row[COLUMNS["state"]].strip().upper(),
        "zip": zip5(row[COLUMNS["zip"]]),
        "phone": phone_number(row[COLUMNS["phone"]]),
        "status": "deactivated" if gone else "active",
    }


def _kept(npi: str, fraction: float, seed: int) -> bool:
    """
    Decide from the NPI and ``seed`` alone whether a provider is in the sample.

    The choice does not depend on the chunk size or the order of the file, so the same
    ``fraction`` and ``seed`` always pick the same providers.
    """
    return zlib.crc32(f"{npi}|{seed}".encode()) % 1_000_000 < int(fraction * 1_000_000)


def _registry_rows(
    path: Path,
    *,
    states: Collection[str],
    fraction: float,
    limit: int | None,
    seed: int,
    taxonomy_map: Mapping[str, str] | None,
    chunksize: int,
) -> Generator[list[Row], None, None]:
    """
    The eligible rows of the file in registry layout, a chunk of the file at a time.

    The options are checked before the first list, so nothing is written for a file or
    an option that cannot be used.
    """
    if not 0 < fraction <= 1:
        raise NppesError(f"fraction must be above 0 and at most 1, not {fraction}")
    if limit is not None and limit < 1:
        raise NppesError(f"limit must be at least 1, not {limit}")
    wanted = {s.upper() for s in states}
    mapping = taxonomy_map or {}
    _check_header(path)
    left = limit
    with closing(_chunks(path, chunksize)) as chunks:
        for chunk in chunks:
            rows = [
                _registry_row(raw, mapping)
                for raw in chunk
                if _eligible(raw, wanted)
                and _kept(raw[COLUMNS["npi"]].strip(), fraction, seed)
            ][:left]
            yield rows
            if left is not None:
                left -= len(rows)
                if not left:
                    return


def _frame(rows: list[Row]) -> pd.DataFrame:
    """``rows`` with the registry columns, all text."""
    return pd.DataFrame(rows, columns=pd.Index(REGISTRY_COLUMNS), dtype=str)


def read_nppes(
    path: Path,
    *,
    states: Collection[str] = (),
    fraction: float = 1.0,
    limit: int | None = None,
    seed: int = 0,
    taxonomy_map: Mapping[str, str] | None = None,
    chunksize: int = 200_000,
) -> pd.DataFrame:
    """
    Read an NPPES download into the registry layout.

    Args:
        path: The ``npidata_pfile_*.csv`` file, or the zip it comes in.
        states: Two-letter codes to keep (for example the three-state slice); empty
            means every US state and DC.
        fraction: Share of the eligible providers to keep, between 0 and 1.
        limit: Stop after this many rows.
        seed: Changes which providers ``fraction`` keeps.
        taxonomy_map: Healthcare taxonomy code -> specialty name. NPPES carries only
            the code, so without a map ``specialty`` holds the code itself.
        chunksize: Rows read at a time.

    Returns:
        One row per provider with the ``npi_registry.csv`` columns, all text.

    Raises:
        NppesError: The file is missing, or lacks a column the reader needs, or
            ``fraction`` or ``limit`` is out of range.
    """
    parts = _registry_rows(
        path,
        states=states,
        fraction=fraction,
        limit=limit,
        seed=seed,
        taxonomy_map=taxonomy_map,
        chunksize=chunksize,
    )
    return _frame([row for part in parts for row in part])


def save_nppes(
    path: Path,
    output: Path,
    *,
    states: Collection[str] = (),
    fraction: float = 1.0,
    limit: int | None = None,
    seed: int = 0,
    taxonomy_map: Mapping[str, str] | None = None,
    chunksize: int = 200_000,
) -> int:
    """
    Write the registry of an NPPES download to ``output``, a chunk at a time.

    The file is the one that ``read_nppes`` followed by ``to_csv`` would write, without
    holding the whole registry in memory, so the national download fits.

    Args:
        path: As in ``read_nppes``.
        output: Registry CSV to write.
        states: As in ``read_nppes``.
        fraction: As in ``read_nppes``.
        limit: As in ``read_nppes``.
        seed: As in ``read_nppes``.
        taxonomy_map: As in ``read_nppes``.
        chunksize: As in ``read_nppes``.

    Returns:
        The number of providers written.

    Raises:
        NppesError: As in ``read_nppes``.
    """
    parts = _registry_rows(
        path,
        states=states,
        fraction=fraction,
        limit=limit,
        seed=seed,
        taxonomy_map=taxonomy_map,
        chunksize=chunksize,
    )
    empty: list[Row] = []
    first = next(parts, empty)
    count = len(first)
    with output.open("w", newline="", encoding="utf-8") as handle:
        _frame(first).to_csv(handle, index=False)
        for part in parts:
            _frame(part).to_csv(handle, index=False, header=False)
            count += len(part)
    return count
