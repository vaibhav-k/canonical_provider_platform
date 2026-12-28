"""What a reviewer may decide, and what a decision does."""

from __future__ import annotations

import re
from collections.abc import Collection

import pandas as pd

from ..npi import is_valid_npi
from ..stress import as_dicts, rows_to_frame
from .ids import provider_id

Row = dict[str, str]

DECISION_COLUMNS = (
    "item_id",
    "kind",
    "decision",
    "chosen_id",
    "note",
    "reviewer",
    "decided_at",
)
ALLOWED = {
    "match": ("match", "new_provider"),
    "fact": ("verify", "retire"),
}


def fact_item(entity_id: str, field: str, value: str) -> str:
    """The item id of one fact."""
    return f"{entity_id}#{field}#{value}"


def validate_decision(
    kind: str, decision: str, chosen_id: str, known_npis: Collection[str]
) -> None:
    """
    Refuse a decision the data contracts do not allow.

    A match names an NPI, which need not be one of the suggestions but must pass the
    check digit and be in the registry. Every other decision names nothing.

    Raises:
        ValueError: The pair of kind and decision, or the chosen NPI, is not allowed.
    """
    if decision not in ALLOWED.get(kind, ()):
        raise ValueError(f"{decision!r} is not a decision on a {kind!r} item")
    if decision != "match":
        if chosen_id:
            raise ValueError(f"the decision {decision!r} takes no NPI")
        return
    if not is_valid_npi(chosen_id) or chosen_id not in known_npis:
        raise ValueError(f"{chosen_id!r} is not an NPI in the registry")


def checked(decisions: pd.DataFrame | None, known_npis: Collection[str]) -> list[Row]:
    """The decisions as rows, each one validated and signed."""
    if decisions is None:
        return []
    rows = as_dicts(decisions)[1]
    for row in rows:
        validate_decision(row["kind"], row["decision"], row["chosen_id"], known_npis)
        if not row["reviewer"].strip():
            raise ValueError(f"the decision on {row['item_id']!r} names no reviewer")
    return rows


def _words(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.lower()))


def _likeness(record: Row) -> tuple[str, ...] | None:
    """Name, address and phone, or ``None`` when one of them is missing."""
    name = _words(
        " ".join(
            record[c] for c in ("first_name", "middle_name", "last_name", "suffix")
        )
    )
    address = _words(record["address"])
    phone = re.sub(r"\D", "", record["phone"])
    if not (name and address and phone):
        return None
    return name, address, _words(record["city"]), _words(record["state"]), phone


def _shared_ids(
    records: pd.DataFrame, matches: list[Row], decisions: list[Row]
) -> dict[str, str]:
    """
    The provider ID of each record a reviewer called a new provider.

    Records in review, or decided as new, are one person when their name, address and
    phone agree and their specialties do not conflict. They take the ID of the one
    decided first. The app shows the same records on one card (``lib/group.ts``).
    """
    new = {
        d["item_id"]: (d["decided_at"], d["item_id"])
        for d in decisions
        if d["kind"] == "match" and not d["chosen_id"]
    }
    pool = set(new)
    pool.update(r["record_id"] for r in matches if r["outcome"] == "needs_review")
    alike: dict[tuple[str, ...], list[Row]] = {}
    for record in as_dicts(records)[1]:
        key = _likeness(record) if record["record_id"] in pool else None
        if key:
            alike.setdefault(key, []).append(record)
    shared = {record_id: provider_id(record_id) for record_id in new}
    for group in alike.values():
        if len({_words(r["specialty"]) for r in group} - {""}) > 1:
            continue
        decided = sorted(new[r["record_id"]] for r in group if r["record_id"] in new)
        for _, record_id in decided:
            shared[record_id] = provider_id(decided[0][1])
    return shared


def decide_matches(
    matches: pd.DataFrame, decisions: list[Row], records: pd.DataFrame
) -> pd.DataFrame:
    """
    Apply the match decisions to the matches.

    Raises:
        ValueError: A decision is about a record the matches do not hold.
    """
    columns, rows = as_dicts(matches)
    by_record = {r["record_id"]: r for r in rows}
    issued = {r["npi"]: r["provider_id"] for r in rows if r["npi"] and r["provider_id"]}
    shared = _shared_ids(records, rows, decisions)
    for decision in decisions:
        if decision["kind"] != "match":
            continue
        row = by_record.get(decision["item_id"])
        if row is None:
            raise ValueError(f"unknown record {decision['item_id']!r}")
        chosen = decision["chosen_id"]
        row.update(
            npi=chosen,
            provider_id=(
                issued.get(chosen, provider_id(chosen))
                if chosen
                else shared[row["record_id"]]
            ),
            outcome="match" if chosen else "no_match",
            score="1.0",
            reason=decision["note"],
            method="review",
        )
    return rows_to_frame(columns, rows)


def facts(decisions: list[Row]) -> list[Row]:
    """The fact decisions, split into the parts of their item ids."""
    result: list[Row] = []
    for decision in decisions:
        if decision["kind"] != "fact":
            continue
        parts = decision["item_id"].split("#", 2)
        if len(parts) != 3:
            raise ValueError(f"unknown fact {decision['item_id']!r}")
        entity, name, value = parts
        result.append(decision | {"entity_id": entity, "field": name, "value": value})
    return result


def history_rows(decisions: list[Row], matches: pd.DataFrame) -> list[Row]:
    """One history row per decision, naming the reviewer and the time."""
    placed = {r["record_id"]: r["provider_id"] for r in as_dicts(matches)[1]}
    rows: list[Row] = []
    for decision in decisions:
        item = decision["item_id"]
        if decision["kind"] == "match":
            entity, change = placed[item], "verified"
            old, new = f"record={item}", decision["decision"]
        else:
            entity, name, value = item.split("#", 2)
            retired = decision["decision"] == "retire"
            change = "historical" if retired else "verified"
            old, new = f"{name}={value}", "" if retired else value
        rows.append(
            {
                "run_id": "",
                "entity_id": entity,
                "change": change,
                "old_value": old,
                "new_value": new,
                "reviewer": decision["reviewer"],
                "decided_at": decision["decided_at"],
            }
        )
    return rows
