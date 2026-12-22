"""
Test the matching on CMS's Doctors and Clinicians file, with its NPI hidden.

The file is a second public source that does not always agree with NPPES. Its NPI is
kept aside as the right answer. CMS and NPPES share some enrolment data, so the figures
are likely to be better than on a private source.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Collection, Mapping
from contextlib import closing
from datetime import date
from pathlib import Path

import pandas as pd

from ..nppes import phone_number, title_case, zip5
from ..schema import SOURCE_COLUMNS
from ..stress import as_dicts, rows_to_frame

Row = dict[str, str]

SOURCE = "cms_dac"
_CHUNK = 200_000
# CMS column -> record column.
_COLUMNS = {
    "Provider First Name": "first_name",
    "Provider Middle Name": "middle_name",
    "Provider Last Name": "last_name",
    "suff": "suffix",
    "Cred": "credential",
    "pri_spec": "specialty",
    "adr_ln_1": "address",
    "adr_ln_2": "suite",
    "City/Town": "city",
    "State": "state",
    "ZIP Code": "zip",
    "Telephone Number": "phone",
}
_TITLED = ("first_name", "middle_name", "last_name", "suffix", "address", "suite")
# CMS specialty -> NPPES specialty, only where the two clearly mean the same.
_SPECIALTIES = {
    "ANESTHESIOLOGY": "Anesthesiology",
    "CARDIOVASCULAR DISEASE (CARDIOLOGY)": "Internal Medicine, Cardiovascular Disease",
    "CERTIFIED REGISTERED NURSE ANESTHETIST (CRNA)": (
        "Nurse Anesthetist, Certified Registered"
    ),
    "CHIROPRACTIC": "Chiropractor",
    "CLINICAL PSYCHOLOGIST": "Psychologist",
    "CLINICAL SOCIAL WORKER": "Social Worker, Clinical",
    "DERMATOLOGY": "Dermatology",
    "EMERGENCY MEDICINE": "Emergency Medicine",
    "FAMILY PRACTICE": "Family Medicine",
    "INTERNAL MEDICINE": "Internal Medicine",
    "NURSE PRACTITIONER": "Nurse Practitioner",
    "OBSTETRICS/GYNECOLOGY": "Obstetrics & Gynecology",
    "OPHTHALMOLOGY": "Ophthalmology",
    "OPTOMETRY": "Optometrist",
    "ORTHOPEDIC SURGERY": "Orthopaedic Surgery",
    "PHYSICAL THERAPY": "Physical Therapist",
    "PHYSICIAN ASSISTANT": "Physician Assistant",
    "PODIATRY": "Podiatrist",
    "UROLOGY": "Urology",
}


def specialty(name: str) -> str:
    """The NPPES name of a CMS specialty, or empty so that it counts neither way."""
    return _SPECIALTIES.get(name.strip().upper(), "")


def _record(row: Row, as_of: date) -> Row:
    """One CMS row in the records layout, with no NPI."""
    record = dict.fromkeys(SOURCE_COLUMNS, "")
    record.update({new: row[old].strip() for old, new in _COLUMNS.items()})
    record.update({c: title_case(record[c]) for c in (*_TITLED, "city")})
    record.update(
        specialty=specialty(record["specialty"]),
        state=record["state"].upper(),
        zip=zip5(record["zip"]),
        phone=phone_number(record["phone"]),
        source_system=SOURCE,
        quality_tier="B",
        source_date=as_of.isoformat(),
    )
    return record


def _rows(path: Path, states: Collection[str]) -> list[Row]:
    """The needed columns of the rows in ``states``."""
    needed = ["NPI", *_COLUMNS]
    present = {str(c) for c in pd.read_csv(path, nrows=0).columns}
    missing = [c for c in needed if c not in present]
    if missing:
        raise ValueError(f"{path.name} lacks column(s): {', '.join(missing)}")
    kept: list[Row] = []
    with closing(
        pd.read_csv(
            path,
            usecols=needed,
            dtype=str,
            keep_default_na=False,
            chunksize=_CHUNK,
        )
    ) as reader:
        for chunk in reader:
            rows = as_dicts(chunk)[1]
            kept += [r for r in rows if not states or r["State"] in states]
    return kept


def read_dac(
    path: Path,
    *,
    states: Collection[str] = (),
    clinicians: int | None = None,
    seed: int = 0,
    as_of: date | None = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """
    Read the CMS file as source records without NPIs.

    Args:
        path: The Doctors and Clinicians national downloadable file.
        states: Two-letter codes to keep; empty means all.
        clinicians: Keep this many clinicians, chosen at random; ``None`` keeps all.
        seed: The same file and seed choose the same clinicians.
        as_of: The date the records carry; today when ``None``.

    Returns:
        The records, one per clinician and place, and the true NPI of each record.

    Raises:
        ValueError: The file lacks a needed column.
    """
    rows = _rows(path, states)
    if clinicians is not None:
        everyone = sorted({r["NPI"] for r in rows})
        picker = random.Random(seed)  # noqa: S311  (a sample, not security)
        chosen = set(picker.sample(everyone, min(clinicians, len(everyone))))
        rows = [r for r in rows if r["NPI"] in chosen]
    records: dict[tuple[str, ...], Row] = {}
    truth: dict[str, str] = {}
    for row in rows:
        record = _record(row, as_of or date.today())
        key = (row["NPI"], *record.values())
        if key in records:
            continue
        record_id = f"{SOURCE}-{len(records) + 1:07d}"
        records[key] = record | {"record_id": record_id}
        truth[record_id] = row["NPI"].strip()
    return rows_to_frame(SOURCE_COLUMNS, list(records.values())), truth


def score(
    matches: pd.DataFrame, truth: Mapping[str, str], registry: pd.DataFrame
) -> dict[str, int | float]:
    """
    Compare each record's matched NPI with the one that was hidden.

    Precision is the share of matches that are right. Recall is the share of records
    whose provider is in ``registry`` that were matched to it.
    """
    known = set(registry["npi"].astype(str))
    counts: Counter[str] = Counter()
    for row in as_dicts(matches)[1]:
        true = truth[row["record_id"]]
        counts["npi_not_in_registry"] += true not in known
        if row["npi"]:
            counts["matched_right" if row["npi"] == true else "matched_wrong"] += 1
        elif row["outcome"] == "needs_review":
            counts["needs_review"] += 1
        else:
            counts["not_matched"] += 1
    right, wrong = counts["matched_right"], counts["matched_wrong"]
    findable = len(truth) - counts["npi_not_in_registry"]
    names = (
        "npi_not_in_registry",
        "matched_right",
        "matched_wrong",
        "needs_review",
        "not_matched",
    )
    return {
        "records": len(truth),
        **{name: counts[name] for name in names},
        "precision": round(right / (right + wrong), 4) if right + wrong else 0.0,
        "recall": round(right / findable, 4) if findable else 0.0,
    }
