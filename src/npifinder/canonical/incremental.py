"""
Take in a delta or new decisions and rebuild only the providers they touch.

Matching looks at every record again, with the model's earlier answers remembered, so
the result is the same as a full run. Survivorship is redone only where it can differ.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date

import pandas as pd

from ..llm import LLMClient
from ..settings import AdjudicatorSettings
from ..stress import as_dicts, rows_to_frame
from .pipeline import Run, build, finish, match_stage
from .survivorship import COLUMNS, Canonical

Row = dict[str, str]

_BY_PROVIDER = (
    "provider",
    "provider_at_location",
    "specialty",
    "lineage",
    "network_link",
    "bridge_record_provider",
)
_YEAR = 365


def _owner(table: str, row: Row) -> str:
    """The provider a row of a canonical table belongs to."""
    if table == "lineage":
        return row["entity_id"].partition("|")[0]
    return row["provider_id"]


def _upsert(records: pd.DataFrame, delta: pd.DataFrame) -> pd.DataFrame:
    columns, rows = as_dicts(records)
    by_id = {r["record_id"]: r for r in rows}
    by_id.update((r["record_id"], r) for r in as_dicts(delta)[1])
    return rows_to_frame(columns, list(by_id.values()))


def _aged(previous: Run, as_of: date) -> set[str]:
    """Providers with a value that has crossed the one-year line since last time."""
    return {
        _owner("lineage", row)
        for row in as_dicts(previous.canonical.lineage)[1]
        if row["band"] != "historical"
        and (previous.as_of - date.fromisoformat(row["source_date"])).days
        <= _YEAR
        < (as_of - date.fromisoformat(row["source_date"])).days
    }


def _renamed(previous: Run, registry: pd.DataFrame) -> set[str]:
    """Providers whose name in NPPES is no longer the one the last run took."""
    names = {r["npi"]: r for r in as_dicts(registry)[1]}
    npi = {r["provider_id"]: r["npi"] for r in as_dicts(previous.canonical.provider)[1]}
    return {
        row["entity_id"]
        for row in as_dicts(previous.canonical.lineage)[1]
        if row["source_system"] == "nppes"
        and row["band"] != "historical"
        and names.get(npi.get(row["entity_id"], ""), {}).get(row["field"])
        != row["value"]
    }


def _changed(previous: Run, matches: pd.DataFrame, delta: pd.DataFrame) -> set[str]:
    """Providers that gained, lost or had changed a record."""
    before = {r["record_id"]: r for r in as_dicts(previous.matches)[1]}
    sent = {r["record_id"] for r in as_dicts(delta)[1]}
    providers: set[str] = set()
    for row in as_dicts(matches)[1]:
        old = before.get(row["record_id"], {})
        if row["record_id"] in sent or old.get("provider_id") != row["provider_id"]:
            providers |= {row["provider_id"], old.get("provider_id", "")}
    return providers - {""}


def _decided(previous: Run, decisions: list[Row], matches: pd.DataFrame) -> set[str]:
    """Providers named by a decision that the last run had not applied."""
    done = {tuple(r.values()) for r in as_dicts(previous.decisions)[1]}
    placed = {r["record_id"]: r["provider_id"] for r in as_dicts(matches)[1]}
    providers: set[str] = set()
    for row in decisions:
        if tuple(row.values()) in done:
            continue
        if row["kind"] == "match":
            providers.add(placed[row["item_id"]])
        else:
            providers.add(row["item_id"].split("#")[0].partition("|")[0])
    return providers


def _splice(previous: Canonical, fresh: Canonical, affected: set[str]) -> Canonical:
    """The last tables, with the affected providers replaced by their new rows."""
    tables: dict[str, list[Row]] = {}
    for name in _BY_PROVIDER:
        kept = [
            r
            for r in as_dicts(getattr(previous, name))[1]
            if _owner(name, r) not in affected
        ]
        tables[name] = kept + as_dicts(getattr(fresh, name))[1]
    rebuilt = {r["record_id"] for r in tables["bridge_record_provider"]}
    moved = {r["record_id"] for r in as_dicts(fresh.bridge_record_provider)[1]}
    sites = [
        r
        for r in as_dicts(previous.bridge_record_location)[1]
        if r["record_id"] in rebuilt - moved
    ]
    tables["bridge_record_location"] = sites + as_dicts(fresh.bridge_record_location)[1]
    used = {r["location_id"] for r in tables["provider_at_location"]}
    places: dict[str, Row] = {}
    for row in as_dicts(previous.location)[1] + as_dicts(fresh.location)[1]:
        known = places.get(row["location_id"])
        if row["location_id"] in used and (
            known is None or tuple(row.values()) < tuple(known.values())
        ):
            places[row["location_id"]] = row
    tables["location"] = [places[key] for key in sorted(places)]
    tables["history"] = as_dicts(fresh.history)[1]
    return Canonical(
        **{
            name: rows_to_frame(columns, tables[name])
            for name, columns in COLUMNS.items()
        }
    )


def run_incremental(
    previous: Run,
    delta: pd.DataFrame,
    *,
    inputs: object,
    registry: pd.DataFrame,
    client: LLMClient | None,
    decisions: pd.DataFrame,
    as_of: date,
    settings: AdjudicatorSettings | None = None,
) -> Run:
    """
    Update the last run with changed and new records and with decisions.

    Args:
        previous: The run to update.
        delta: Changed and new records; a record id seen before is replaced.
        inputs: The verified feed, feed groups and specialty names now.
        registry: NPPES rows.
        client: The model for doubtful records, or ``None``.
        decisions: Every reviewer decision so far.
        as_of: The day the run describes.
        settings: How the model is asked.

    Returns:
        The same tables a full run over all the records would give. ``history``
        holds only the changes of this run.
    """
    if not isinstance(inputs, type(previous.inputs)):
        raise TypeError("inputs must be a Slice")
    current = replace(inputs, records=_upsert(previous.inputs.records, delta))
    matched = match_stage(
        current,
        registry=registry,
        client=client,
        previous=previous,
        decisions=decisions,
        settings=settings,
    )
    affected = (
        _changed(previous, matched.matches, delta)
        | _decided(previous, matched.decisions, matched.matches)
        | _aged(previous, as_of)
        | _renamed(previous, registry)
    )
    if not current.verified.equals(previous.inputs.verified):
        affected |= set(previous.canonical.provider["provider_id"].astype(str))
    matches = [r for r in as_dicts(matched.matches)[1] if r["provider_id"] in affected]
    wanted = {r["record_id"] for r in matches}
    columns, records = as_dicts(current.records)
    lineage = [
        r
        for r in as_dicts(previous.canonical.lineage)[1]
        if _owner("lineage", r) in affected
    ]
    fresh = build(
        rows_to_frame(columns, [r for r in records if r["record_id"] in wanted]),
        rows_to_frame([str(c) for c in matched.matches.columns], matches),
        current,
        rows_to_frame(COLUMNS["lineage"], lineage),
        as_of,
        previous.bands,
        [
            d
            for d in matched.decisions
            if d["kind"] == "match"
            or d["item_id"].split("#")[0].partition("|")[0] in affected
        ],
        registry,
    )
    canonical = _splice(previous.canonical, fresh, affected)
    run = finish(
        current,
        matched,
        canonical,
        previous=previous,
        as_of=as_of,
        bands=previous.bands,
        run_type="incremental",
    )
    run.summary["affected_providers"] = len(affected)
    return run


def apply_decisions(
    run: Run, decisions: pd.DataFrame, *, registry: pd.DataFrame | None = None
) -> Run:
    """A run with reviewer decisions applied, without new data."""
    empty = rows_to_frame([str(c) for c in run.inputs.records.columns], [])
    return run_incremental(
        run,
        empty,
        inputs=run.inputs,
        registry=run.inputs.registry if registry is None else registry,
        client=None,
        decisions=decisions,
        as_of=run.as_of,
    )
