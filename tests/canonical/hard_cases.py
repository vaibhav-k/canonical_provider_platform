# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
"""Records that tell matching by state apart from matching everything at once."""

from __future__ import annotations

from functools import cache

import pandas as pd

from canonical.registries import big_registry, npi
from npifinder.canonical.pipeline import standardise
from npifinder.canonical.slice import build_slice


def _row(record_id: str, held: pd.Series[str], **fields: str) -> dict[str, str]:
    """A record that agrees with the registry row ``held``."""
    row = {
        "record_id": record_id,
        "source_system": "A",
        "npi": "",
        "first_name": held["first_name"],
        "middle_name": "",
        "last_name": held["last_name"],
        "suffix": "",
        "credential": "MD",
        "specialty": held["specialty"],
        "address": held["practice_address"],
        "suite": "",
        "city": held["city"],
        "state": held["state"],
        "zip": held["zip"],
        "phone": held["phone"],
        "source_date": "2026-11-01",
    }
    return row | fields


def _entry(number: int, state: str, **fields: str) -> dict[str, str]:
    values = {
        "npi": npi(number),
        "first_name": "Delia",
        "last_name": "Quenby",
        "credential": "MD",
        "specialty": "Family Medicine",
        "practice_address": f"{number} Birch Lane",
        "city": "Dallas" if state == "TX" else "Tulsa",
        "state": state,
        "zip": "75001" if state == "TX" else "74103",
        "phone": f"918-555-{number:04d}",
        "status": "active",
    }
    return values | fields


def _whole_run_facts(
    registry: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    """
    Records whose answer depends on something held in another state.

    Each would be decided differently by a task that only saw its own state.
    """
    alike = {"first_name": "Ines", "last_name": "Ambrose"}
    shared = {"practice_address": "40 Cedar Court", "phone": "918-555-9999"}
    entries = [
        _entry(501, "TX"),
        # "Delma" is a first name of its own, though only Oklahoma has one.
        _entry(502, "OK", first_name="Delma", last_name="Farrow"),
        # Two entries that cannot be told apart; an Oklahoma record holds one.
        _entry(511, "TX", **alike, **shared),
        _entry(512, "TX", **alike, **shared),
        # Registered in Oklahoma, with a record practising in Texas.
        _entry(521, "OK", first_name="Orla", last_name="Vantrell"),
        _entry(522, "OK", first_name="Orsa", last_name="Bixby"),
    ]
    held = [pd.Series(e) for e in entries]
    moved = {"state": "TX", "city": "Dallas", "zip": "75001"}
    records = [
        _row("Z1", held[0], first_name="Delma"),
        _row("Z2", held[2], npi=held[2]["npi"], state="OK", city="Tulsa"),
        _row("Z3", held[2]),
        _row("Z4", held[4], npi=held[4]["npi"], **moved),
        _row("Z5", held[4], first_name="Orsa", **moved),
    ]
    return pd.concat([registry, pd.DataFrame(entries)], ignore_index=True), records


@cache
def raw_inputs() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Records as the sources hold them, the registry and the specialty names."""
    registry = big_registry(140)
    data = build_slice(
        registry,
        states=("TX", "OK", "AR"),
        neighbour_zips=(),
        providers=60,
        records_per_provider=8,
        seed=1,
    )
    texas, other = (registry[registry["state"] == s] for s in ("TX", "OK"))
    one, two, away = texas.iloc[0], texas.iloc[1], other.iloc[0]
    stranger = {
        "first_name": "Zebulon",
        "last_name": "Quist",
        "address": "77 Far Road",
        "zip": "78799",
        "phone": "512-555-7777",
    }
    extra = [
        # Registered in OK, practising in TX: the entry is in another state.
        _row("X1", away, npi=away["npi"], state="TX", zip="75001"),
        _row("X2", away, state="TX", zip="75001"),
        # No state at all, so every state is in reach.
        _row("X3", one, state=""),
        _row("X4", one, state="", phone="", npi=one["npi"]),
        # Same name and phone as a provider of another state.
        _row("X5", two, state="NM", city="Santa Fe", zip="87501"),
        # Nothing to match on.
        _row("X6", two, first_name="", last_name="", phone="", address=""),
        # A state the registry does not know, and two spellings of one.
        _row("X7", one, state="ZZ", phone="999-555-0000"),
        _row("X8", one, state=" tx "),
        # Two records of one provider that the registry does not hold.
        _row("X9", one, **stranger),
        _row("Y1", one, **stranger),
    ]
    records = pd.concat([data.records, pd.DataFrame(extra)], ignore_index=True)
    registry, more = _whole_run_facts(registry)
    records = pd.concat([records, pd.DataFrame(more)], ignore_index=True)
    registry.loc[registry["npi"] == npi(9), "status"] = "deactivated"
    return records.fillna(""), registry, dict(data.taxonomy)


def records_and_registry() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Standardised records of a small slice, and the registry they come from."""
    records, registry, taxonomy = raw_inputs()
    return standardise(records, taxonomy), registry.copy()
