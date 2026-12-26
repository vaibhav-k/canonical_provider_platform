"""
Test data in which values change on known dates.

Some true values of the holdout sites change on a day in the recent past. A record
dated on or after that day gives the new value, unless its feed group lags behind and
still sends the old one. Blank and wrong values stay as they are, so the data keeps its
noise. Every change is listed, so a rule that picks values can be scored against it.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from ..stress import as_dicts, rows_to_frame
from .ids import street_without_unit

Row = dict[str, str]

VALUE_FIELDS = ("phone", "hours", "accepting_new_patients")
CHANGE_COLUMNS = ["npi", "address", "field", "old_value", "new_value", "changed_on"]
_SOONEST = 30  # a change is at least this many days old


@dataclass(frozen=True)
class Changed:
    """The records and true values after the changes, and the list of them."""

    records: pd.DataFrame
    holdout: pd.DataFrame
    changes: pd.DataFrame


def _digits(value: str) -> str:
    return "".join(c for c in value if c.isdigit())


def _says(field: str, row: Row, value: str) -> bool:
    """Whether a record gives this value, however it writes it."""
    if field == "phone":
        return _digits(row[field]) == _digits(value)
    if field == "address":
        return street_without_unit(row[field]) == street_without_unit(value)
    return row[field] == value


def _new_value(field: str, old: str, hours: list[str], rng: random.Random) -> str:
    if field == "phone":
        return f"({rng.randint(200, 989)}) 555-{rng.randrange(10_000):04d}"
    if field == "address":
        # Another house number on the same street: a move within the same ZIP.
        number, _, street = old.partition(" ")
        moved = str(rng.randrange(1000, 9999))
        while moved == number:
            moved = str(rng.randrange(1000, 9999))
        return f"{moved} {street}"
    if field == "accepting_new_patients":
        return "N" if old == "Y" else "Y"
    return rng.choice([h for h in hours if h != old] or [f"{old} (new)"])


def _report_change(
    change: Row,
    theirs: list[Row],
    groups: dict[str, str],
    lag: float,
    rng: random.Random,
) -> None:
    """Give records dated after a change the new value, except from lagging groups."""
    field = change["field"]
    stale: dict[str, bool] = {}
    for row in theirs:
        group = groups.get(row["source_system"], row["source_system"])
        if group not in stale:
            stale[group] = rng.random() < lag
        if row["source_date"] < change["changed_on"] or stale[group]:
            continue
        if _says(field, row, change["old_value"]):
            row[field] = change["new_value"]


def change_values(
    records: pd.DataFrame,
    holdout: pd.DataFrame,
    answer_key: pd.DataFrame,
    feeds: pd.DataFrame,
    *,
    as_of: date,
    share: float = 0.5,
    move_share: float = 0.0,
    lag: float = 0.2,
    within_days: int = 730,
    seed: int = 0,
) -> Changed:
    """
    Change some true values on known days and rewrite the records to match.

    Args:
        records: Source records.
        holdout: One true row for each provider site, in the records layout.
        answer_key: The true provider of each record.
        feeds: ``source_system`` to ``feed_group``.
        as_of: The day the data describes.
        share: Chance that a phone, hours or new-patient value of a site changes.
        move_share: Chance that a site moves.
        lag: Chance that a feed group still sends the old value after a change.
        within_days: The oldest a change can be, at least 31.
        seed: The same inputs and seed give the same data.

    Raises:
        ValueError: A share is not between 0 and 1, or ``within_days`` is too small.
    """
    for name, chance in (("share", share), ("move_share", move_share), ("lag", lag)):
        if not 0 <= chance <= 1:
            raise ValueError(f"{name} must be between 0 and 1, not {chance}")
    if within_days <= _SOONEST:
        raise ValueError(f"within_days must be above {_SOONEST}, not {within_days}")
    rng = random.Random(seed)  # noqa: S311  (reproducible noise, not security)
    columns, rows = as_dicts(records)
    owner = {r["record_id"]: r["true_provider_id"] for r in as_dicts(answer_key)[1]}
    mine: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        mine[owner[row["record_id"]]].append(row)
    groups = {f["source_system"]: f["feed_group"] for f in as_dicts(feeds)[1]}
    truth_columns, sites = as_dicts(holdout)
    hours = sorted({s["hours"] for s in sites if s["hours"]})
    changes: list[Row] = []
    for site in sites:
        old = dict(site)
        theirs = [
            r for r in mine[f"P{old['npi']}"] if _says("address", r, old["address"])
        ]
        for field in (*VALUE_FIELDS, "address"):
            chance = move_share if field == "address" else share
            if not old[field] or rng.random() >= chance:
                continue
            day = as_of - timedelta(rng.randrange(_SOONEST, within_days))
            site[field] = _new_value(field, old[field], hours, rng)
            change = {
                "npi": old["npi"],
                "address": old["address"],
                "field": field,
                "old_value": old[field],
                "new_value": site[field],
                "changed_on": day.isoformat(),
            }
            changes.append(change)
            _report_change(change, theirs, groups, lag, rng)
    return Changed(
        rows_to_frame(columns, rows),
        rows_to_frame(truth_columns, sites),
        rows_to_frame(CHANGE_COLUMNS, changes),
    )
