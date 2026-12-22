"""
The demo's data: about 30 synthetic records a provider in a few adjacent states.

The records come from ``synth``. Added here: a second practice location for some
providers, office hours, an accepting-new-patients flag, spellings of specialties that
differ by source system, a verified feed, and a holdout of true values that the
pipeline never sees.
"""

from __future__ import annotations

import random
import tempfile
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from ..npi import is_valid_npi
from ..schema import SOURCE_COLUMNS
from ..stress import as_dicts, rows_to_frame
from ..synth import DEFAULT_AS_OF, NoiseLevels, synthesize_stream

Row = dict[str, str]

RECORD_COLUMNS = [*SOURCE_COLUMNS, "hours", "accepting_new_patients"]
FEED_COLUMNS = ["source_system", "feed_group"]

_SYSTEMS = 60
_FEED_GROUPS = 40
_VERIFIED_SYSTEM = "verified_roster"
_MISSING_SHARE = 0.31
_SECOND_SITE_SHARE = 0.15
_OUT_OF_STATE_SHARE = 0.3
_SECOND_SITE_RECORDS = 0.3
_VERIFIED_SHARE = 0.095
_REPORTS_TRUTH = 0.85
_BLANK_SHARE = 0.05
_HOURS = (
    "Mon-Fri 08:00-17:00",
    "Mon-Fri 09:00-18:00",
    "Mon-Thu 07:30-16:30",
    "Mon-Sat 09:00-15:00",
)
_SITE_FIELDS = (
    ("address", "practice_address"),
    ("suite", "practice_suite"),
    ("city", "city"),
    ("state", "state"),
    ("zip", "zip"),
    ("phone", "phone"),
)


@dataclass(frozen=True)
class Slice:
    """
    The tables of a demo slice.

    Attributes:
        records: What the source systems hold.
        verified: True values for a share of providers, as a verification feed.
        holdout: True values for another share, kept back to measure accuracy.
        answer_key: The true provider of each record.
        feeds: The feed group of each source system.
        taxonomy: Source spelling of a specialty to its standard name.
        registry: The NPPES rows of the providers in the slice.
    """

    records: pd.DataFrame
    verified: pd.DataFrame
    holdout: pd.DataFrame
    answer_key: pd.DataFrame
    feeds: pd.DataFrame
    taxonomy: dict[str, str]
    registry: pd.DataFrame


@dataclass(frozen=True)
class _Site:
    """One true practice location of a provider and what is true there."""

    fields: Row
    hours: str
    accepting: str


def pull_rule(
    records: pd.DataFrame,
    owner: Mapping[str, str],
    *,
    states: Collection[str],
    neighbour_zips: Collection[str],
) -> pd.DataFrame:
    """
    Keep every record of a provider seen in ``states``, wherever the record is.

    A record with no usable NPI outside ``states`` cannot be tied to such a provider,
    so it is kept only when its ZIP is in ``neighbour_zips``.

    Args:
        records: Records with ``record_id``, ``npi``, ``state`` and ``zip``.
        owner: Record id to the provider it belongs to.
        states: The states of the slice.
        neighbour_zips: ZIP codes just outside them.
    """
    _, rows = as_dicts(records)
    inside = {owner[r["record_id"]] for r in rows if r["state"] in states}
    kept = [
        r
        for r in rows
        if owner[r["record_id"]] in inside
        and (
            r["state"] in states
            or is_valid_npi(r["npi"])
            or r["zip"][:5] in neighbour_zips
        )
    ]
    return rows_to_frame([str(c) for c in records.columns], kept)


def _choose(
    registry: pd.DataFrame,
    states: Collection[str],
    providers: int,
    rng: random.Random,
) -> tuple[list[Row], list[Row]]:
    """The providers of the slice, and every registry row as a possible second site."""
    _, rows = as_dicts(registry)
    local = [r for r in rows if r["state"] in states and r["status"] == "active"]
    if not local:
        raise ValueError(f"no provider of the registry practises in {sorted(states)}")
    return rng.sample(local, min(providers, len(local))), rows


def _sites(
    chosen: list[Row],
    everyone: list[Row],
    states: Collection[str],
    rng: random.Random,
) -> dict[str, list[_Site]]:
    """One true site per provider, and a second one for some."""
    away = [r for r in everyone if r["state"] not in states]
    second = set(
        rng.sample(range(len(chosen)), round(len(chosen) * _SECOND_SITE_SHARE))
    )
    sites: dict[str, list[_Site]] = {}
    for index, row in enumerate(chosen):
        places = [row]
        if index in second:
            pool = away if away and rng.random() < _OUT_OF_STATE_SHARE else everyone
            places.append(rng.choice(pool))
        sites[f"P{row['npi']}"] = [
            _Site(
                {name: place[source] for name, source in _SITE_FIELDS},
                rng.choice(_HOURS),
                rng.choice("YN"),
            )
            for place in places
        ]
    return sites


def _synthesise(
    chosen: list[Row], records_per_provider: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Records and answer key for every chosen provider, from the synthesiser."""
    noise = NoiseLevels(
        systems=max(_SYSTEMS, records_per_provider + 1),
        record_counts=(records_per_provider,),
        record_weights=(1.0,),
    )
    registry = rows_to_frame(list(chosen[0]), chosen)
    with tempfile.TemporaryDirectory() as directory:
        synthesize_stream(
            registry,
            Path(directory),
            seed=seed,
            coverage=1.0,
            hidden=0,
            no_npi=0,
            noise=noise,
        )
        records = pd.read_csv(
            Path(directory) / "source_records.csv", dtype=str, keep_default_na=False
        )
        key = pd.read_csv(
            Path(directory) / "pool_truth.csv", dtype=str, keep_default_na=False
        )
    return records, key


def _report(truth: str, others: Sequence[str], rng: random.Random) -> str:
    """What one record says where the true value is ``truth``."""
    roll = rng.random()
    if roll < _BLANK_SHARE:
        return ""
    if roll < _BLANK_SHARE + _REPORTS_TRUTH:
        return truth
    return rng.choice(others)


def _decorate(
    rows: list[Row],
    owner: Mapping[str, str],
    sites: Mapping[str, list[_Site]],
    rng: random.Random,
) -> None:
    """Move some records to the second site and add hours and the accepting flag."""
    for row in rows:
        places = sites[owner[row["record_id"]]]
        site = places[0]
        if len(places) > 1 and rng.random() < _SECOND_SITE_RECORDS:
            site = places[1]
            row.update(site.fields)
        row["hours"] = _report(site.hours, _HOURS, rng)
        row["accepting_new_patients"] = _report(site.accepting, "YN", rng)


def _spellings(name: str) -> tuple[str, str, str]:
    """The ways source systems write one specialty."""
    short = name.replace("Medicine", "Med").replace(", ", " - ")
    return name, name.upper(), short


def _respell(rows: list[Row], rng: random.Random) -> dict[str, str]:
    """Give each source system its own spelling style; return the way back."""
    style: dict[str, int] = {}
    taxonomy: dict[str, str] = {}
    for row in rows:
        standard = row["specialty"]
        if not standard:
            continue
        system = row["source_system"]
        if system not in style:
            style[system] = rng.randrange(3)
        spelled = _spellings(standard)[style[system]]
        row["specialty"] = spelled
        taxonomy[spelled] = standard
    return taxonomy


def _set_npi_share(rows: list[Row], key: dict[str, Row], rng: random.Random) -> None:
    """
    Blank or restore NPIs until the missing or invalid share is the SOW's 31%.

    The synthesiser draws a quality tier per system, so on its own the share moves by
    several points from one seed to the next.
    """
    unusable = {"missing", "invalid_checksum"}
    without = [r for r in rows if key[r["record_id"]]["npi_status"] in unusable]
    carrying = [r for r in rows if key[r["record_id"]]["npi_status"] == "valid"]
    gap = round(len(rows) * _MISSING_SHARE) - len(without)
    if gap > 0:
        for row in rng.sample(carrying, min(gap, len(carrying))):
            row["npi"] = ""
            key[row["record_id"]]["npi_status"] = "missing"
        return
    for row in rng.sample(without, -gap):
        row["npi"] = key[row["record_id"]]["true_npi"]
        key[row["record_id"]]["npi_status"] = "valid"


def _truth_rows(
    providers: Sequence[Row],
    sites: Mapping[str, list[_Site]],
    system: str,
    as_of: date,
    rng: random.Random,
) -> list[Row]:
    """One true record per provider and site, in the records layout."""
    rows: list[Row] = []
    for provider in providers:
        for site in sites[f"P{provider['npi']}"]:
            row = dict.fromkeys(RECORD_COLUMNS, "")
            row.update({c: provider[c] for c in RECORD_COLUMNS if c in provider})
            row.update(site.fields)
            row.update(
                record_id=f"{system}-{len(rows) + 1:06d}",
                source_system=system,
                quality_tier="A",
                source_date=(as_of - timedelta(rng.randrange(90))).isoformat(),
                hours=site.hours,
                accepting_new_patients=site.accepting,
            )
            rows.append(row)
    return rows


def _feeds(systems: Collection[str], rng: random.Random) -> pd.DataFrame:
    """Put the source systems into feed groups, so that some share an upstream feed."""
    rows = [
        {"source_system": s, "feed_group": f"feed{rng.randrange(_FEED_GROUPS):02d}"}
        for s in sorted(systems)
    ]
    rows.append({"source_system": _VERIFIED_SYSTEM, "feed_group": _VERIFIED_SYSTEM})
    return rows_to_frame(FEED_COLUMNS, rows)


def build_slice(
    registry: pd.DataFrame,
    *,
    states: Sequence[str],
    neighbour_zips: Collection[str],
    providers: int = 20_000,
    records_per_provider: int = 30,
    seed: int = 0,
) -> Slice:
    """
    Build the demo data for a few adjacent states.

    Args:
        registry: NPPES rows of the states and their neighbours.
        states: Two-letter codes of the slice.
        neighbour_zips: ZIP codes just outside the slice (see ``pull_rule``).
        providers: Active providers to take from ``states``.
        records_per_provider: Source records per provider.
        seed: The same inputs and seed give the same slice.

    Raises:
        ValueError: A size is below one, or no provider is in ``states``.
    """
    if providers < 1 or records_per_provider < 1:
        raise ValueError("providers and records_per_provider must be at least 1")
    rng = random.Random(seed)  # noqa: S311  (reproducible noise, not security)
    chosen, everyone = _choose(registry, states, providers, rng)
    sites = _sites(chosen, everyone, states, rng)
    frame, key_frame = _synthesise(chosen, records_per_provider, seed)
    _, rows = as_dicts(frame)
    key_columns, key_rows = as_dicts(key_frame)
    key = {r["record_id"]: r for r in key_rows}
    owner = {record: row["true_provider_id"] for record, row in key.items()}
    _decorate(rows, owner, sites, rng)
    taxonomy = _respell(rows, rng)
    kept = pull_rule(
        rows_to_frame(RECORD_COLUMNS, rows),
        owner,
        states=states,
        neighbour_zips=neighbour_zips,
    )
    _, rows = as_dicts(kept)
    _set_npi_share(rows, key, rng)
    sample = rng.sample(chosen, 2 * round(len(chosen) * _VERIFIED_SHARE))
    half = len(sample) // 2
    verified = _truth_rows(sample[:half], sites, _VERIFIED_SYSTEM, DEFAULT_AS_OF, rng)
    holdout = _truth_rows(sample[half:], sites, "holdout_truth", DEFAULT_AS_OF, rng)
    taxonomy.update(
        {r["specialty"]: r["specialty"] for r in verified if r["specialty"]}
    )
    return Slice(
        records=rows_to_frame(RECORD_COLUMNS, rows),
        verified=rows_to_frame(RECORD_COLUMNS, verified),
        holdout=rows_to_frame(RECORD_COLUMNS, holdout),
        answer_key=rows_to_frame(key_columns, [key[r["record_id"]] for r in rows]),
        feeds=_feeds({r["source_system"] for r in rows}, rng),
        taxonomy=taxonomy,
        registry=rows_to_frame(list(chosen[0]), chosen),
    )


def refresh(data: Slice, *, changed: float = 0.05, seed: int = 1) -> pd.DataFrame:
    """
    A two-week delta: a share of the records again, with a new phone and a later date.

    Args:
        data: The slice to refresh.
        changed: Share of its records that change.
        seed: The same slice and seed give the same delta.

    Raises:
        ValueError: ``changed`` is not between 0 and 1.
    """
    if not 0 <= changed <= 1:
        raise ValueError(f"changed must be between 0 and 1, not {changed}")
    rng = random.Random(seed)  # noqa: S311  (reproducible noise, not security)
    _, rows = as_dicts(data.records)
    delta = rng.sample(rows, round(len(rows) * changed))
    for row in delta:
        row["phone"] = f"{rng.randint(200, 989)}-555-{rng.randrange(10_000):04d}"
        row["source_date"] = (DEFAULT_AS_OF + timedelta(14)).isoformat()
    return rows_to_frame(RECORD_COLUMNS, delta)


def write_slice(data: Slice, directory: Path) -> None:
    """Write each table of the slice to ``directory`` as CSV."""
    directory.mkdir(parents=True, exist_ok=True)
    taxonomy = rows_to_frame(
        ["source_value", "standard"],
        [{"source_value": k, "standard": v} for k, v in sorted(data.taxonomy.items())],
    )
    tables = {
        "records": data.records,
        "verified": data.verified,
        "holdout": data.holdout,
        "answer_key": data.answer_key,
        "feeds": data.feeds,
        "taxonomy": taxonomy,
        "npi_registry": data.registry,
    }
    for name, table in tables.items():
        table.to_csv(directory / f"{name}.csv", index=False)
