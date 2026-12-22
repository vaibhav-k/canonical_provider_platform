"""
Read a real provider extract (the client's records, in the client's column names).

The generated data in ``synth`` is invented. This module takes an extract of real
records instead and writes the same data folder, so that ``npifinder --data-dir``
runs on it unchanged. Nothing here sends data anywhere; run it where the data lives.

Real records come with one answer that needs no labelling: the NPI that a record
already carries. Records whose NPI is well formed and found in the registry are the
candidates for the hidden-NPI test. A share of them have the NPI blanked and go to
``hidden_npi_test.csv``, with the true NPI in the answer key; the rest stay in the
pool. Records with a missing or unverified NPI have no known answer, so there is no
rows for ``no_npi_test.csv``: those cases need hand labels or the review queue.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import cast

import pandas as pd

from .npi import is_valid_npi
from .schema import ANSWER_KEY_COLUMNS, PAIR_COLUMNS, SOURCE_COLUMNS
from .stress import as_dicts, rows_to_frame
from .synth import Dataset

# Columns the matchers cannot work without.
REQUIRED = ("npi", "first_name", "last_name")
# What an unmapped column is filled with, when it is not blank.
_DEFAULTS = {"source_system": "EXTRACT", "quality_tier": "U"}


class ExtractError(ValueError):
    """The extract or its column mapping cannot be used."""


def clean_npi(value: str) -> str:
    """The digits of an NPI cell, without spreadsheet noise such as ``.0`` or dashes."""
    text = value.strip()
    if re.fullmatch(r"\d+\.0+", text):
        text = text.split(".")[0]
    return re.sub(r"\D", "", text)


def read_mapping(path: Path) -> dict[str, str]:
    """
    Read a column mapping: a JSON object from the extract's column to ours.

    Raises:
        ExtractError: The file is not a JSON object of text to text.
    """
    loaded: object = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(loaded, dict):
        items = cast("dict[object, object]", loaded)
        if all(isinstance(k, str) and isinstance(v, str) for k, v in items.items()):
            return {str(k): str(v) for k, v in items.items()}
    raise ExtractError(f"{path} must be a JSON object of column to column names")


def _check_mapping(columns: list[str], mapping: dict[str, str]) -> None:
    """Raise ``ExtractError`` naming whatever is wrong with ``mapping``."""
    absent = [column for column in mapping if column not in columns]
    if absent:
        raise ExtractError(f"the extract has no column {', '.join(absent)}")
    unknown = [target for target in mapping.values() if target not in SOURCE_COLUMNS]
    if unknown:
        raise ExtractError(
            f"{', '.join(unknown)} is not a column of source_records.csv; "
            f"choose from {', '.join(SOURCE_COLUMNS)}"
        )
    targets = list(mapping.values())
    repeated = sorted({t for t in targets if targets.count(t) > 1})
    if repeated:
        raise ExtractError(f"more than one column is mapped to {', '.join(repeated)}")


def standardize(extract: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """
    The extract in the layout of ``source_records.csv``.

    Args:
        extract: The client's records, every column as text.
        mapping: The extract's column to ours. Columns not named keep their name, so an
            extract that already uses our names needs an empty mapping.

    Returns:
        A frame with ``SOURCE_COLUMNS``. Missing optional columns are blank,
        ``record_id`` is numbered when absent, and the NPI holds digits only.

    Raises:
        ExtractError: The mapping is unusable, a required column is not supplied or a
            ``record_id`` repeats.
    """
    columns, rows = as_dicts(extract)
    _check_mapping(columns, mapping)
    supplied = {mapping.get(c, c) for c in columns}
    missing = [column for column in REQUIRED if column not in supplied]
    if missing:
        raise ExtractError(f"no column for {', '.join(missing)}; add it to the mapping")
    out: list[dict[str, str]] = []
    for number, row in enumerate(rows, start=1):
        renamed = {mapping.get(c, c): v.strip() for c, v in row.items()}
        record = {c: renamed.get(c, _DEFAULTS.get(c, "")) for c in SOURCE_COLUMNS}
        if "record_id" not in supplied:
            record["record_id"] = f"E{number:09d}"
        record["npi"] = clean_npi(record["npi"])
        out.append(record)
    ids = [r["record_id"] for r in out]
    if len(set(ids)) != len(ids):
        raise ExtractError("record_id repeats; each record needs its own")
    return rows_to_frame(SOURCE_COLUMNS, out)


def _npi_status(npi: str, known: set[str]) -> str:
    """How far an NPI can be trusted as an answer."""
    if not npi:
        return "missing"
    if not is_valid_npi(npi):
        return "invalid_checksum"
    return "valid" if npi in known else "not_in_registry"


def build_extract_dataset(
    records: pd.DataFrame, registry: pd.DataFrame, *, hidden: int, seed: int
) -> Dataset:
    """
    Split real records into a pool and a hidden-NPI test, with answers from their NPIs.

    Args:
        records: Output of ``standardize``.
        registry: The NPI registry the matchers search.
        hidden: Records to hold out with the NPI blanked, capped at half of those whose
            NPI is well formed and found in the registry (so a pool is left).
        seed: Same records and seed hold out the same rows.

    Returns:
        A ``Dataset``. ``no_npi_test`` and ``labelled_pairs`` are empty: real records
        without a usable NPI have no known answer.
    """
    _, registry_rows = as_dicts(registry)
    deactivated = {r["npi"]: r["status"] == "deactivated" for r in registry_rows}
    known = set(deactivated)
    _, rows = as_dicts(records)
    statuses = [_npi_status(r["npi"], known) for r in rows]
    candidates = [i for i, s in enumerate(statuses) if s == "valid"]
    rng = random.Random(seed)  # noqa: S311  (reproducible split, not security)
    held = set(rng.sample(candidates, min(hidden, len(candidates) // 2)))

    def truth(i: int) -> dict[str, str]:
        valid = statuses[i] == "valid"
        npi = rows[i]["npi"] if valid else ""
        return {
            "record_id": rows[i]["record_id"],
            "true_provider_id": f"P{npi}" if valid else "",
            "true_npi": npi,
            "npi_status": statuses[i],
            "quality_tier": rows[i]["quality_tier"],
            "case_type": "real_hidden_npi" if i in held else "real_record",
            "true_npi_deactivated": str(bool(deactivated.get(npi, False))),
        }

    def source(indices: list[int], blank_npi: bool) -> pd.DataFrame:
        picked = [
            {**rows[i], "npi": "" if blank_npi else rows[i]["npi"]} for i in indices
        ]
        return rows_to_frame(SOURCE_COLUMNS, picked)

    pool_ids = [i for i in range(len(rows)) if i not in held]
    held_ids = sorted(held)
    return Dataset(
        npi_registry=registry,
        source_records=source(pool_ids, blank_npi=False),
        hidden_npi_test=source(held_ids, blank_npi=True),
        no_npi_test=rows_to_frame(SOURCE_COLUMNS, []),
        answer_key=rows_to_frame(ANSWER_KEY_COLUMNS, [truth(i) for i in held_ids]),
        pool_truth=rows_to_frame(ANSWER_KEY_COLUMNS, [truth(i) for i in pool_ids]),
        labelled_pairs=rows_to_frame(PAIR_COLUMNS, []),
    )
