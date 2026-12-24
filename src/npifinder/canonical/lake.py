"""
What the Fabric notebooks call, so that a notebook cell is only an import and a call.

Nothing here needs Spark to be installed: the session is passed in.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Collection, Mapping
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Protocol

import pandas as pd

from ..llm import AzureClient, BudgetedClient, LLMClient
from ..pipeline import read_csv
from ..settings import AdjudicatorSettings, load_settings
from ..stress import as_dicts, rows_to_frame
from ..synth import DEFAULT_AS_OF
from .decisions import DECISION_COLUMNS, validate_decision
from .incremental import run_incremental
from .pipeline import Run, run_full
from .slice import Slice
from .store import load_run, read_slice, save_run
from .survivorship import COLUMNS

Row = dict[str, str]

SEARCH_COLUMNS = [
    "provider_id",
    "npi",
    "name",
    "specialty",
    "address",
    "city",
    "state",
    "zip",
    "phone",
    "accepting_new_patients",
]
DETAIL_COLUMNS = [
    "field",
    "value",
    "source_system",
    "source_date",
    "confidence",
    "band",
]

_WORD = re.compile(r"[a-z_][a-z0-9_]*")


class _Writer(Protocol):
    def format(self, name: str) -> _Writer: ...
    def mode(self, name: str) -> _Writer: ...
    def option(self, key: str, value: str) -> _Writer: ...
    def saveAsTable(self, name: str) -> None: ...  # noqa: N802 (Spark's name)


class _Frame(Protocol):
    @property
    def write(self) -> _Writer: ...


class SparkSession(Protocol):
    """The two calls of a Spark session used here."""

    def sql(self, statement: str) -> object:
        """Run one statement."""
        ...

    def createDataFrame(  # noqa: N802 (Spark's name)
        self, data: list[tuple[str, ...]], schema: str
    ) -> _Frame:
        """A Spark frame of ``data``."""
        ...


def run_folder(
    data: Path,
    out: Path,
    *,
    previous: Path | None = None,
    delta: Path | None = None,
    decisions: Path | None = None,
    client: LLMClient | None = None,
    settings: AdjudicatorSettings | None = None,
    as_of: date | None = None,
    resume: bool = False,
) -> Run:
    """
    Build the canonical tables from a data folder and save them in ``out``.

    A ``previous`` run is updated: IDs and history carry over. With ``resume``, a run
    already in ``out`` counts as ``previous``, so a notebook can be run again. A
    decisions file that does not exist yet is ignored.
    """
    if resume and previous is None and (out / "run.json").is_file():
        previous = out
    inputs = read_slice(data)
    registry = read_csv(data / "registry.csv")
    made = None
    if decisions is not None and decisions.is_file():
        made = read_csv(decisions)
    if previous is None:
        run = run_full(
            inputs,
            registry=registry,
            client=client,
            as_of=as_of or DEFAULT_AS_OF,
            decisions=made,
            settings=settings,
        )
    else:
        last = load_run(previous)
        if delta is None:
            changed = rows_to_frame([str(c) for c in inputs.records.columns], [])
        else:
            changed = read_csv(delta)
        newest = [date.fromisoformat(r["source_date"]) for r in as_dicts(changed)[1]]
        run = run_incremental(
            last,
            changed,
            inputs=inputs,
            registry=registry,
            client=client,
            decisions=last.decisions if made is None else made,
            as_of=as_of or max([last.as_of, *newest]),
            settings=settings,
        )
    save_run(run, out)
    return run


def silver_tables(run: Run) -> dict[str, pd.DataFrame]:
    """The tables a run adds to the lakehouse."""
    log = {"as_of": run.as_of.isoformat()} | {
        name: str(value) for name, value in run.summary.items()
    }
    return {name: getattr(run.canonical, name) for name in COLUMNS} | {
        "matches": run.matches,
        "exceptions": run.exceptions,
        "decisions": run.decisions,
        "run_log": rows_to_frame(list(log), [log]),
    }


def bronze_tables(inputs: Slice, registry: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """What the sources, the verified feed and NPPES sent, unchanged."""
    taxonomy = [
        {"source_value": k, "standard": v} for k, v in sorted(inputs.taxonomy.items())
    ]
    return {
        "records": inputs.records,
        "verified": inputs.verified,
        "feeds": inputs.feeds,
        "taxonomy": rows_to_frame(["source_value", "standard"], taxonomy),
        "registry": registry,
    }


def save_tables(
    spark: SparkSession,
    tables: Mapping[str, pd.DataFrame],
    schema: str,
    *,
    append: Collection[str] = (),
) -> None:
    """
    Save each table as a Delta table of text columns.

    Args:
        spark: The notebook's session.
        tables: Table name to rows.
        schema: Lakehouse schema to write into.
        append: Tables that grow from run to run; the others are replaced.

    Raises:
        ValueError: ``schema`` is not a plain lower-case name.
    """
    if not _WORD.fullmatch(schema):
        raise ValueError(f"schema must be a plain name, not {schema!r}")
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {schema}")
    for name, table in tables.items():
        columns, rows = as_dicts(table)
        frame = spark.createDataFrame(
            [tuple(row[c] for c in columns) for row in rows],
            ", ".join(f"`{c}` STRING" for c in columns),
        )
        writer = frame.write.format("delta")
        if name in append:
            # An older table may lack a column that a newer wheel writes.
            writer = writer.mode("append").option("mergeSchema", "true")
        else:
            writer = writer.mode("overwrite").option("overwriteSchema", "true")
        writer.saveAsTable(f"{schema}.{name}")


def _by(table: pd.DataFrame, key: str) -> dict[str, list[Row]]:
    grouped: dict[str, list[Row]] = {}
    for row in as_dicts(table)[1]:
        grouped.setdefault(row[key], []).append(row)
    return grouped


def active_sites(run: Run) -> list[Row]:
    """
    Every active practice location, with ``SEARCH_COLUMNS`` and ``location_id``.

    Sorted by name, provider and address.
    """
    tables = run.canonical
    places = {r["location_id"]: r for r in as_dicts(tables.location)[1]}
    providers = {r["provider_id"]: r for r in as_dicts(tables.provider)[1]}
    specialties = _by(tables.specialty, "provider_id")
    found: list[Row] = []
    for site in as_dicts(tables.provider_at_location)[1]:
        if site["band"] != "active":
            continue
        provider = providers[site["provider_id"]]
        row = (
            site
            | places[site["location_id"]]
            | {
                "npi": provider["npi"],
                "name": " ".join(
                    provider[c] for c in ("first_name", "last_name") if provider[c]
                ),
                "specialty": ", ".join(
                    r["specialty"]
                    for r in specialties.get(site["provider_id"], [])
                    if r["band"] == "active"
                ),
            }
        )
        found.append({c: row[c] for c in (*SEARCH_COLUMNS, "location_id")})
    found.sort(key=lambda r: (r["name"], r["provider_id"], r["address"]))
    return found


def search_providers(
    run: Run,
    *,
    name: str = "",
    specialty: str = "",
    city: str = "",
    state: str = "",
    zip_code: str = "",
    limit: int = 50,
) -> pd.DataFrame:
    """
    Active practice locations that fit every filter given. Blank filters fit all.

    ``name`` and ``specialty`` match part of the text; the others match the whole
    value. Case is ignored.
    """
    wanted = {"city": city, "state": state, "zip": zip_code}
    found = [
        {c: row[c] for c in SEARCH_COLUMNS}
        for row in active_sites(run)
        if name.casefold() in row["name"].casefold()
        and specialty.casefold() in row["specialty"].casefold()
        and all(not v or v.casefold() == row[k].casefold() for k, v in wanted.items())
    ]
    return rows_to_frame(SEARCH_COLUMNS, found[:limit])


def provider_detail(run: Run, provider_id: str) -> pd.DataFrame:
    """Every value held for a provider, with its source, date, confidence and band."""
    places = {
        r["location_id"]: ", ".join(r[c] for c in ("address", "city", "state", "zip"))
        for r in as_dicts(run.canonical.location)[1]
    }
    rows: list[Row] = []
    for row in as_dicts(run.canonical.lineage)[1]:
        owner = row["entity_id"].partition("|")[0]
        if owner != provider_id:
            continue
        if row["field"] == "location":
            row["value"] = places.get(row["value"], row["value"])
        rows.append({c: row[c] for c in DETAIL_COLUMNS})
    return rows_to_frame(DETAIL_COLUMNS, rows)


def add_decision(
    path: Path,
    run: Run,
    item_id: str,
    kind: str,
    decision: str,
    *,
    reviewer: str,
    chosen_id: str = "",
    note: str = "",
) -> None:
    """
    Add one reviewer decision to the decisions file.

    It takes effect when the next run reads the file. This is for one reviewer at a
    time: the check for an earlier decision and the write are two steps.

    Raises:
        ValueError: The decision is not allowed, or the item was already decided.
    """
    validate_decision(kind, decision, chosen_id, set(run.inputs.registry["npi"]))
    rows = as_dicts(read_csv(path))[1] if path.is_file() else []
    for row in rows:
        if row["item_id"] == item_id:
            raise ValueError(f"Already decided by {row['reviewer']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not rows
    with path.open("w" if new else "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(DECISION_COLUMNS))
        if new:
            writer.writeheader()
        writer.writerow(
            {
                "item_id": item_id,
                "kind": kind,
                "decision": decision,
                "chosen_id": chosen_id,
                "note": note,
                "reviewer": reviewer,
                "decided_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        )


def model(
    endpoint: str, deployment: str, api_key: str
) -> tuple[LLMClient, AdjudicatorSettings]:
    """
    The chat deployment a notebook uses; read the key from Key Vault, never type it.

    Raises:
        SettingsError: A value is missing or wrong.
    """
    azure = load_settings(
        {
            "AZURE_OPENAI_ENDPOINT": endpoint,
            "AZURE_OPENAI_CHAT_DEPLOYMENT": deployment,
            "AZURE_OPENAI_API_KEY": api_key,
        },
        dotenv=None,
        need=("chat",),
    )
    client = BudgetedClient(AzureClient(azure), azure.max_calls, azure.embed_batch)
    return client, azure.adjudicator
