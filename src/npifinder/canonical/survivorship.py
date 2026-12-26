"""
Choose one value per field and say how far to trust it.

A value is ordered by whether it is verified, then by its latest source date, then by
the number of independent feed groups that report it, then by the value itself, so the
order of the input never decides. Every output table is derived from the lineage rows.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date

import pandas as pd

from ..normalize import norm_zip
from ..stress import as_dicts, rows_to_frame
from .ids import location_id, street_without_unit

Row = dict[str, str]

PROVIDER_FIELDS = ("first_name", "middle_name", "last_name", "suffix", "credential")
# The name fields NPPES settles for a provider with an NPI.
_OFFICIAL_FIELDS = ("first_name", "last_name")
_PLACE_FIELDS = ("address", "city", "state", "zip")
_SITE_FIELDS = ("suite", "phone", "hours", "accepting_new_patients")
_HISTORICAL = "historical"
# Independent feed groups after which a practice location counts as fully reported.
# Not a share of all groups: that would retire every second site.
_CORROBORATING_GROUPS = 3
# Below this a location is listed, if at all, with nothing about it marked active.
_CORROBORATED_SITE = 0.4

COLUMNS: dict[str, list[str]] = {
    "provider": ["provider_id", "npi", *PROVIDER_FIELDS, "first_seen"],
    "location": ["location_id", *_PLACE_FIELDS],
    "provider_at_location": ["provider_id", "location_id", *_SITE_FIELDS, "band"],
    "specialty": ["provider_id", "specialty", "band"],
    "lineage": [
        "entity_id",
        "field",
        "value",
        "source_system",
        "source_date",
        "confidence",
        "band",
    ],
    "history": [
        "run_id",
        "entity_id",
        "change",
        "old_value",
        "new_value",
        "reviewer",
        "decided_at",
    ],
    "network_link": ["provider_id", "network"],
    "bridge_record_provider": ["record_id", "provider_id"],
    "bridge_record_location": ["record_id", "location_id"],
}


@dataclass(frozen=True)
class Bands:
    """Lowest confidence of an active and of an unconfirmed value."""

    active: float = 0.7
    unconfirmed: float = 0.3

    def of(self, confidence: float) -> str:
        """The band of a confidence score."""
        if confidence >= self.active:
            return "active"
        return "unconfirmed" if confidence >= self.unconfirmed else _HISTORICAL


@dataclass(frozen=True)
class Canonical:
    """The canonical tables of one run."""

    provider: pd.DataFrame
    location: pd.DataFrame
    provider_at_location: pd.DataFrame
    specialty: pd.DataFrame
    lineage: pd.DataFrame
    history: pd.DataFrame
    network_link: pd.DataFrame
    bridge_record_provider: pd.DataFrame
    bridge_record_location: pd.DataFrame


@dataclass(frozen=True)
class _Claim:
    """One source saying that a field has a value."""

    value: str
    system: str
    group: str
    day: str
    verified: bool = False


@dataclass
class _Entity:
    """A provider, or a provider at a location, and what sources say of it."""

    claims: dict[str, list[_Claim]] = field(
        default_factory=lambda: defaultdict(list[_Claim])
    )

    def add(self, row: Row, fields: tuple[str, ...], source: _Claim) -> None:
        for name in fields:
            if row.get(name):
                self.claims[name].append(
                    _Claim(
                        row[name],
                        source.system,
                        source.group,
                        source.day,
                        source.verified,
                    )
                )


def map_specialty(value: str, taxonomy: Mapping[str, str]) -> str:
    """The standard name of a source spelling; an unknown spelling stays as it is."""
    return taxonomy.get(value, value)


def _choose(claims: list[_Claim]) -> tuple[_Claim, float]:
    """The winning value, as its latest claim, and its share of the feed groups."""
    by_value: dict[str, list[_Claim]] = defaultdict(list)
    for claim in claims:
        by_value[claim.value].append(claim)

    def rank(value: str) -> tuple[bool, str, int]:
        said = by_value[value]
        return (
            any(c.verified for c in said),
            max(c.day for c in said),
            len({c.group for c in said}),
        )

    value = max(sorted(by_value), key=rank)
    said = by_value[value]
    share = len({c.group for c in said}) / len({c.group for c in claims})
    best = max(sorted(said, key=lambda c: c.system), key=lambda c: (c.verified, c.day))
    return best, share


def _score(best: _Claim, share: float, support: float, as_of: date) -> float:
    """Confidence in the winning value, from 0 to 1."""
    score = share * support
    if (as_of - date.fromisoformat(best.day)).days > 365:
        score *= 0.5
    return round(max(score, 0.95) if best.verified else score, 4)


def _lineage_row(
    entity: str, name: str, best: _Claim, confidence: float, bands: Bands
) -> Row:
    return {
        "entity_id": entity,
        "field": name,
        "value": best.value,
        "source_system": best.system,
        "source_date": best.day,
        "confidence": str(confidence),
        "band": bands.of(confidence),
    }


class _Gathered:
    """Every claim of a run, by entity, and the bridges from records to entities."""

    def __init__(self, groups: Mapping[str, str], taxonomy: Mapping[str, str]) -> None:
        self.groups = groups
        self.taxonomy = taxonomy
        self.entities: dict[str, _Entity] = defaultdict(_Entity)
        self.unmapped: set[tuple[str, str]] = set()
        self.records: list[Row] = []
        self.sites: list[Row] = []
        self.networks: set[tuple[str, str]] = set()
        # group -> latest date it reported the provider, and the sites it listed
        self.latest: dict[str, dict[str, str]] = defaultdict(dict)

    def add(self, provider: str, rows: list[Row], truths: list[Row]) -> None:
        """Take in the source records and verified rows of one provider."""
        places = _places(rows + truths)
        marked = {r["record_id"] for r in truths}
        for row in sorted(rows + truths, key=lambda r: r["record_id"]):
            verified = row["record_id"] in marked
            system = row["source_system"]
            group = self.groups.get(system, system)
            source = _Claim("", system, group, row["source_date"], verified)
            person = self.entities[provider]
            person.add(row, PROVIDER_FIELDS, source)
            self._specialty(provider, row, source)
            self.latest[provider][group] = max(
                source.day, self.latest[provider].get(group, "")
            )
            if not verified:
                self.records.append(
                    {"record_id": row["record_id"], "provider_id": provider}
                )
                self.networks.add((provider, group))
            place = places.get(
                (street_without_unit(row["address"]), row["state"].upper())
            )
            if place is not None:
                self._site(provider, row, place, source)

    def _specialty(self, provider: str, row: Row, source: _Claim) -> None:
        raw = row.get("specialty", "")
        if not raw:
            return
        if raw not in self.taxonomy:
            self.unmapped.add((provider, raw))
        spelled = {"specialty": map_specialty(raw, self.taxonomy)}
        self.entities[provider].add(spelled, ("specialty",), source)

    def _site(self, provider: str, row: Row, place: Row, source: _Claim) -> None:
        location = location_id(**_address_of(place))
        entity = f"{provider}|{location}"
        site = self.entities[entity]
        site.add({"location": location}, ("location",), source)
        site.add(place | {"address": row["address"]}, _PLACE_FIELDS, source)
        site.add(row, _SITE_FIELDS, source)
        if not source.verified:
            self.sites.append({"record_id": row["record_id"], "location_id": location})


def _address_of(place: Row) -> Row:
    return {
        "address": place["address"],
        "city": place["city"],
        "state": place["state"],
        "zip_code": place["zip"],
    }


def _commonest(values: list[str]) -> str:
    """The most frequent value, the smallest on a tie, or empty."""
    counts = Counter(values)
    return min(counts, key=lambda v: (-counts[v], v), default="")


def _places(rows: list[Row]) -> dict[tuple[str, str], Row]:
    """
    One full address per street and state of a provider.

    A record with no city or ZIP then lands on the same location as the others.
    """
    seen: dict[tuple[str, str], list[Row]] = defaultdict(list)
    for row in rows:
        street = street_without_unit(row["address"])
        if street:
            seen[(street, row["state"].upper())].append(row)
    places: dict[tuple[str, str], Row] = {}
    for key, listed in seen.items():
        places[key] = {
            "address": key[0],
            "city": _commonest([r["city"].title() for r in listed if r["city"]]),
            "state": key[1],
            "zip": _commonest(
                [norm_zip(r["zip"]) for r in listed if norm_zip(r["zip"])]
            ),
        }
    return places


class _Ruled:
    """What reviewers have said about facts."""

    def __init__(self, decisions: Sequence[Row]) -> None:
        self.verified: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
        self.retired: dict[tuple[str, str], set[str]] = defaultdict(set)
        for row in decisions:
            key = (row["entity_id"], row["field"])
            if row["decision"] == "retire":
                self.retired[key].add(row["value"])
            else:
                self.verified[key][row["value"]] = row["decided_at"][:10]

    def claims(self, key: tuple[str, str], claims: list[_Claim]) -> list[_Claim]:
        """The claims, with verified values marked (and added if no one sends them)."""
        verified = self.verified.get(key, {})
        marked = [
            replace(c, verified=True) if c.value in verified else c for c in claims
        ]
        said = {c.value for c in claims}
        marked += [
            _Claim(value, "reviewer", "reviewer", day, verified=True)
            for value, day in verified.items()
            if value not in said
        ]
        return marked


def _site_confidence(
    gathered: _Gathered,
    provider: str,
    claims: list[_Claim],
    as_of: date,
) -> float:
    """How far to trust that the provider practises at a location."""
    best, _ = _choose(claims)
    listing = {c.group for c in claims}
    newest = max(c.day for c in claims)
    absent = sum(
        1
        for group, day in gathered.latest[provider].items()
        if group not in listing and day > newest
    )
    support = len(listing) / (len(listing) + absent)
    reporting = len(listing | set(gathered.latest[provider]))
    corroboration = min(1.0, len(listing) / min(_CORROBORATING_GROUPS, reporting))
    return _score(best, corroboration, support, as_of)


def _field_rows(
    entity: str,
    name: str,
    claims: list[_Claim],
    ruled: _Ruled,
    as_of: date,
    bands: Bands,
    site_confidence: float | None,
) -> list[Row]:
    """Retired values first, as historical, then the value now in force."""
    retired = ruled.retired.get((entity, name), set())
    claims = ruled.claims((entity, name), claims)
    rows: list[Row] = []
    for value in sorted(retired):
        said = [c for c in claims if c.value == value]
        if said:
            best, share = _choose(said)
            row = _lineage_row(entity, name, best, _score(best, share, 1, as_of), bands)
            rows.append(row | {"band": _HISTORICAL})
    live = [c for c in claims if c.value not in retired]
    if live:
        best, share = _choose(live)
        confidence = (
            site_confidence
            if name == "location" and site_confidence is not None
            else _score(best, share, 1.0, as_of)
        )
        rows.append(_lineage_row(entity, name, best, confidence, bands))
    return rows


def _official(
    claims: list[_Claim], key: tuple[str, str], value: str, ruled: _Ruled
) -> list[_Claim]:
    """
    The NPPES name in place of what sources say, unless a reviewer has ruled.

    It takes the latest date of the field's own claims, not the day of the run, so that
    an incremental run dates it as a full run does.
    """
    if ruled.verified.get(key) or value in ruled.retired.get(key, set()):
        return claims
    day = max(c.day for c in claims)
    return [_Claim(value, "nppes", "nppes", day, verified=True)]


def _resolve_entity(
    gathered: _Gathered,
    entity: str,
    as_of: date,
    bands: Bands,
    ruled: _Ruled,
    official: Row,
) -> list[Row]:
    facts = gathered.entities[entity]
    provider, _, location = entity.partition("|")
    confidence: float | None = None
    gone = False
    if location:
        claims = ruled.claims((entity, "location"), facts.claims["location"])
        confidence = _site_confidence(gathered, provider, claims, as_of)
        gone = bands.of(confidence) == _HISTORICAL or location in ruled.retired.get(
            (entity, "location"), set()
        )
    rows: list[Row] = []
    for name, claims in facts.claims.items():
        if not location and name in _OFFICIAL_FIELDS and official.get(name):
            claims = _official(claims, (entity, name), official[name], ruled)
        rows += _field_rows(entity, name, claims, ruled, as_of, bands, confidence)
    if gone:
        for row in rows:
            row["band"] = _HISTORICAL
    elif confidence is not None and confidence < _CORROBORATED_SITE:
        for row in rows:
            if row["band"] == "active":
                row["band"] = "unconfirmed"
    return rows


def _resolve(
    gathered: _Gathered,
    as_of: date,
    bands: Bands,
    ruled: _Ruled,
    official: Mapping[str, Row],
) -> dict[str, list[Row]]:
    """One lineage row for every field of every entity, and one per retired value."""
    return {
        entity: _resolve_entity(
            gathered, entity, as_of, bands, ruled, official.get(entity, {})
        )
        for entity in gathered.entities
    }


def _history_row(entity: str, change: str, old: str, new: str) -> Row:
    row = dict.fromkeys(COLUMNS["history"], "")
    row.update(entity_id=entity, change=change, old_value=old, new_value=new)
    return row


def _compare(
    resolved: dict[str, list[Row]], previous: list[Row]
) -> tuple[list[Row], list[Row]]:
    """
    Set this run against the last one.

    Returns the superseded values, kept as historical, and the history of changes. A
    value that was historical and comes back no newer than before stays historical,
    unless the whole provider or site had gone: then nothing replaced the value, as
    when a reviewer's decision is undone and made again.
    """
    before: dict[tuple[str, str], list[Row]] = defaultdict(list)
    for row in previous:
        before[(row["entity_id"], row["field"])].append(row)
    held = {r["entity_id"] for r in previous if r["band"] != _HISTORICAL}
    kept: list[Row] = []
    changes = [
        _history_row(entity, "new", "", "")
        for entity in resolved
        if not any(key[0] == entity for key in before)
    ]
    now = {(r["entity_id"], r["field"]): r for rows in resolved.values() for r in rows}
    for key, old_rows in before.items():
        current = now.get(key)
        for old in old_rows:
            if current is None or current["value"] != old["value"]:
                kept.append(old | {"band": _HISTORICAL})
                if old["band"] != _HISTORICAL:
                    changes.append(_change(key[0], old, current))
            elif (
                old["band"] == _HISTORICAL
                and key[0] in held
                and current["source_date"] <= old["source_date"]
            ):
                current["band"] = _HISTORICAL
    return kept, changes


def _change(entity: str, old: Row, current: Row | None) -> Row:
    value = f"{old['field']}={old['value']}"
    if current is None:
        return _history_row(entity, _HISTORICAL, value, "")
    return _history_row(entity, "changed", old["value"], current["value"])


def _tables(
    resolved: dict[str, list[Row]], kept: list[Row], npi: Mapping[str, str], as_of: date
) -> dict[str, list[Row]]:
    """The provider, location and specialty tables, read from the lineage rows."""
    values: dict[str, dict[str, Row]] = defaultdict(dict)
    for row in sorted(kept, key=lambda r: (r["source_date"], r["value"])):
        values[row["entity_id"]][row["field"]] = row
    for entity, rows in resolved.items():
        values[entity].update((r["field"], r) for r in rows)
    tables: dict[str, list[Row]] = defaultdict(list)
    locations: dict[str, Row] = {}
    for entity, fields in sorted(values.items()):
        provider, _, location = entity.partition("|")
        read = {name: row["value"] for name, row in fields.items()}
        if not location:
            tables["provider"].append(
                {name: read.get(name, "") for name in PROVIDER_FIELDS}
                | {
                    "provider_id": provider,
                    "npi": npi.get(provider, ""),
                    "first_seen": as_of.isoformat(),
                }
            )
            if "specialty" in fields:
                tables["specialty"].append(
                    {
                        "provider_id": provider,
                        "specialty": read["specialty"],
                        "band": fields["specialty"]["band"],
                    }
                )
            continue
        place = {"location_id": location} | {
            name: read.get(name, "") for name in _PLACE_FIELDS
        }
        known = locations.get(location)
        if known is None or tuple(place.values()) < tuple(known.values()):
            locations[location] = place
        tables["provider_at_location"].append(
            {name: read.get(name, "") for name in _SITE_FIELDS}
            | {
                "provider_id": provider,
                "location_id": location,
                "band": fields["location"]["band"],
            }
        )
    tables["location"] = [locations[key] for key in sorted(locations)]
    return tables


def _by_provider(records: list[Row], owner: Mapping[str, str]) -> dict[str, list[Row]]:
    grouped: dict[str, list[Row]] = defaultdict(list)
    for row in records:
        provider = owner.get(row["record_id"], "")
        if provider:
            grouped[provider].append(row)
    return grouped


def survive(
    records: pd.DataFrame,
    matches: pd.DataFrame,
    verified: pd.DataFrame,
    feeds: pd.DataFrame,
    previous_lineage: pd.DataFrame | None,
    as_of: date,
    bands: Bands = Bands(),
    *,
    taxonomy: Mapping[str, str],
    decisions: Sequence[Row] = (),
    registry_names: Mapping[str, Row] | None = None,
) -> Canonical:
    """
    Build the canonical tables from matched records.

    Args:
        records: Source records.
        matches: ``record_id``, ``provider_id`` (empty while unplaced) and ``npi``.
        verified: Verified values, in the records layout, tied to providers by NPI.
        feeds: ``source_system`` to ``feed_group``.
        previous_lineage: The lineage of the run before, if there was one.
        as_of: The day the run describes.
        bands: Cutoffs of the confidence bands.
        taxonomy: Source spelling of a specialty to its standard name.
        decisions: Reviewer decisions on facts: ``entity_id``, ``field``, ``value``,
            ``decision`` (``verify`` or ``retire``) and ``decided_at``.
        registry_names: NPI to its NPPES ``first_name`` and ``last_name``, which
            replace what sources say of a provider with that NPI.
    """
    matched = as_dicts(matches)[1]
    owner = {m["record_id"]: m["provider_id"] for m in matched}
    npi = {m["provider_id"]: m["npi"] for m in matched if m["npi"]}
    by_npi = {number: provider for provider, number in npi.items() if provider}
    groups = {f["source_system"]: f["feed_group"] for f in as_dicts(feeds)[1]}
    gathered = _Gathered(groups, taxonomy)
    truths = as_dicts(verified)[1]
    confirmed = _by_provider(
        truths, {v["record_id"]: by_npi.get(v["npi"], "") for v in truths}
    )
    for provider, rows in sorted(_by_provider(as_dicts(records)[1], owner).items()):
        # Verified rows go in with the records, so both use the same locations.
        gathered.add(provider, rows, confirmed.get(provider, []))
    names = registry_names or {}
    official = {p: names[n] for p, n in npi.items() if n in names}
    resolved = _resolve(gathered, as_of, bands, _Ruled(decisions), official)
    previous = [] if previous_lineage is None else as_dicts(previous_lineage)[1]
    kept, changes = (
        ([], []) if previous_lineage is None else _compare(resolved, previous)
    )
    changes += [
        _history_row(provider, "unmapped", "", raw)
        for provider, raw in gathered.unmapped
    ]
    lineage = [r for rows in resolved.values() for r in rows]
    listed = {(r["entity_id"], r["field"], r["value"]) for r in lineage}
    kept = [r for r in kept if (r["entity_id"], r["field"], r["value"]) not in listed]
    lineage += kept
    tables = _tables(resolved, kept, npi, as_of)
    tables["lineage"] = sorted(
        lineage, key=lambda r: (r["entity_id"], r["field"], r["value"])
    )
    tables["history"] = sorted(
        changes, key=lambda r: (r["entity_id"], r["change"], r["new_value"])
    )
    tables["network_link"] = [
        {"provider_id": p, "network": n} for p, n in sorted(gathered.networks)
    ]
    tables["bridge_record_provider"] = sorted(
        gathered.records, key=lambda r: r["record_id"]
    )
    tables["bridge_record_location"] = sorted(
        gathered.sites, key=lambda r: r["record_id"]
    )
    return Canonical(
        **{
            name: rows_to_frame(columns, tables.get(name, []))
            for name, columns in COLUMNS.items()
        }
    )
