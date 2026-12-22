"""
Build a source-record dataset from any NPI registry.

The matchers need records that look like what a payer's source systems hold: the same
provider written many ways, with a missing, wrong or valid NPI. ``synthesize`` takes a
registry (the synthetic one, or a slice of the real NPPES file read by ``read_nppes``)
and writes records for it, plus the answer keys the evaluation needs.

Everything is seeded, so the same registry and seed always give the same dataset. The
noise levels are guesses about what source systems look like, not measurements: they
stand in until real records can be profiled.

How a provider becomes records:

* Each source system has a quality tier (A clean, B some noise, C messy) that sets how
  much it garbles names, addresses and phones and how often it carries an NPI.
* A provider gets one to five records from different systems.
* Some providers have moved (a record carries another address) or changed surname (a
  record carries the old one). Hard cases that need no setup (same name, same address,
  group practices) are taken from the registry itself and named in ``case_type``.
* Two test sets are held out of the pool: records whose NPI is hidden (the provider
  has another valid-NPI record in the pool) and records that never had a usable NPI.
"""

from __future__ import annotations

import csv
import json
import random
import re
import string
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pandas as pd

from .normalize import NICKNAMES
from .npi import is_valid_npi
from .schema import (
    ANSWER_KEY_COLUMNS,
    PAIR_COLUMNS,
    REGISTRY_COLUMNS,
    SOURCE_COLUMNS,
)
from .stress import as_dicts, rows_to_frame

Row = dict[str, str]

_CREDENTIALS = {
    "MD": ["MD", "M.D."],
    "DO": ["DO", "D.O."],
    "NP": ["NP", "FNP-C", "APRN"],
    "DDS": ["DDS", "D.D.S."],
    "PT": ["PT", "DPT"],
}
_ABBREVIATIONS = {
    "Street": "St",
    "Avenue": "Ave",
    "Boulevard": "Blvd",
    "Drive": "Dr",
    "Road": "Rd",
    "Parkway": "Pkwy",
}
_ABBREVIATION = re.compile(r"\b(" + "|".join(_ABBREVIATIONS) + r")\b")
_NON_DIGIT = re.compile(r"\D")


class SynthError(ValueError):
    """The registry cannot be turned into a dataset."""


_TIER_SHARES = (
    "name_swap_share",
    "name_combined_share",
    "accent_share",
    "broad_specialty_share",
    "blank_city_share",
)


def _tiers(a: float, b: float, c: float) -> Callable[[], dict[str, float]]:
    """A default for a per-tier share: the values for tiers A, B and C."""
    return lambda: {"A": a, "B": b, "C": c}


def _chance(share: float, rng: random.Random) -> bool:
    """True with probability ``share``; draws nothing when the share is zero."""
    return share > 0.0 and rng.random() < share


# A fixed date, not today's, so the same registry and seed always give the same dataset.
DEFAULT_AS_OF = date(2026, 12, 21)
_FIRST_YEAR = 2021


@dataclass(frozen=True)
class NoiseLevels:
    """
    How messy the source records are. The defaults are guesses, not measurements.

    Attributes:
        systems: Number of source systems (stand-ins for the 600+ real ones).
        tier_weights: Share of the systems in each quality tier (A clean, C messy).
        npi_present: Share of records that carry an NPI, by tier.
        wrong_owner_share: Of the records that carry an NPI, the share that carry
            another provider's NPI.
        invalid_share: Of the records without a usable NPI, the share that carry a
            mistyped one rather than none.
        record_counts: How many records a provider can have.
        record_weights: Chance of each count in ``record_counts``.
        mover_share: Share of providers who also appear at an old address.
        name_change_share: Share of providers who also appear under an old surname.
        old_address_share: For a mover, the share of records at the old address.
        old_name_share: For a surname change, the share of records under the old name.
        name_swap_share: By tier, the share of records with first and last name swapped.
        name_combined_share: By tier, the share that hold "Last, First" in the
            last-name field and nothing in the first-name field.
        accent_share: By tier, the share with an accent added to a name.
        broad_specialty_share: By tier, the share that give only the broad specialty
            (the part before the comma) where the registry has the full name.
        blank_city_share: By tier, the share with no city.
        hyphen_drop_share: In tiers B and C, the share of hyphenated surnames written
            with the first part only.
        as_of: The latest date a record can carry, as if the data were pulled on that
            day. Records are dated from 2021 to 2026 and never after this date.
    """

    systems: int = 60
    tier_weights: dict[str, float] = field(
        default_factory=lambda: {"A": 0.3, "B": 0.4, "C": 0.3}
    )
    npi_present: dict[str, float] = field(
        default_factory=lambda: {"A": 0.92, "B": 0.70, "C": 0.45}
    )
    wrong_owner_share: float = 0.012
    invalid_share: float = 0.33
    record_counts: tuple[int, ...] = (1, 2, 3, 4, 5)
    record_weights: tuple[float, ...] = (0.15, 0.30, 0.30, 0.15, 0.10)
    mover_share: float = 0.06
    name_change_share: float = 0.03
    old_address_share: float = 0.35
    old_name_share: float = 0.45
    name_swap_share: dict[str, float] = field(default_factory=_tiers(0.0, 0.01, 0.03))
    name_combined_share: dict[str, float] = field(
        default_factory=_tiers(0.0, 0.01, 0.03)
    )
    accent_share: dict[str, float] = field(default_factory=_tiers(0.0, 0.03, 0.05))
    broad_specialty_share: dict[str, float] = field(
        default_factory=_tiers(0.0, 0.15, 0.25)
    )
    blank_city_share: dict[str, float] = field(default_factory=_tiers(0.0, 0.0, 0.05))
    hyphen_drop_share: float = 0.25
    as_of: date = DEFAULT_AS_OF

    def __post_init__(self) -> None:
        """Reject values that cannot be used, naming the field."""
        for name in (
            "wrong_owner_share",
            "invalid_share",
            "mover_share",
            "name_change_share",
            "old_address_share",
            "old_name_share",
            "hyphen_drop_share",
        ):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise SynthError(f"{name} must be between 0 and 1")
        for name in _TIER_SHARES:
            shares: dict[str, float] = getattr(self, name)
            if set(shares) != set(self.tier_weights):
                raise SynthError(f"{name} needs the same tiers as tier_weights")
            if not all(0.0 <= v <= 1.0 for v in shares.values()):
                raise SynthError(f"{name} must be between 0 and 1")
        if set(self.npi_present) != set(self.tier_weights):
            raise SynthError("npi_present needs the same tiers as tier_weights")
        if len(self.record_counts) != len(self.record_weights):
            raise SynthError("record_weights needs one weight per record count")
        if self.systems < 1:
            raise SynthError("systems must be at least 1")
        if self.as_of < date(_FIRST_YEAR, 1, 1):
            raise SynthError(f"as_of must be in {_FIRST_YEAR} or later")


@dataclass(frozen=True)
class Dataset:
    """The tables of a dataset, in the layout of the files the command line reads."""

    npi_registry: pd.DataFrame
    source_records: pd.DataFrame
    hidden_npi_test: pd.DataFrame
    no_npi_test: pd.DataFrame
    answer_key: pd.DataFrame
    pool_truth: pd.DataFrame
    labelled_pairs: pd.DataFrame


@dataclass
class Provider:
    """One registry provider and the facts the record writer needs."""

    row: Row
    case: str = "standard"
    prev_last: str = ""
    old_site: Row | None = None

    @property
    def npi(self) -> str:
        """The provider's true NPI."""
        return self.row["npi"]

    @property
    def provider_id(self) -> str:
        """A stable id for the provider, derived from the NPI."""
        return f"P{self.npi}"


# ---------------------------------------------------------------- small text helpers


def _aliases() -> dict[str, list[str]]:
    """Canonical first name -> its nicknames, from the matcher's own table."""
    table: dict[str, list[str]] = defaultdict(list)
    for nick, canonical in NICKNAMES.items():
        table[canonical].append(nick.title())
    return dict(table)


_ALIASES = _aliases()


def _typo(text: str, rng: random.Random) -> str:
    """Drop, swap or replace one inner letter of ``text`` (short words are kept)."""
    if len(text) < 4:
        return text
    i = rng.randrange(1, len(text) - 1)
    roll = rng.random()
    if roll < 0.4:
        return text[:i] + text[i + 1 :]
    if roll < 0.8:
        return text[:i] + text[i + 1] + text[i] + text[i + 2 :]
    return text[:i] + rng.choice(string.ascii_lowercase) + text[i + 1 :]


def _abbreviate(street: str) -> str:
    """Write ``Street`` as ``St`` and so on."""
    return _ABBREVIATION.sub(lambda m: _ABBREVIATIONS[m[1]], street)


def _phone_format(phone: str, tier: str, rng: random.Random) -> str:
    """Write a phone number the way a source system of this tier might."""
    digits = _NON_DIGIT.sub("", phone)
    roll = rng.random()
    if tier == "A" or roll < 0.5 or len(digits) != 10:
        return phone
    if roll < 0.7:
        return f"({digits[:3]}) {digits[3:6]}-{digits[6:]}"
    if roll < 0.85:
        return digits
    if tier == "C":
        return "" if roll < 0.93 else digits[:6] + digits[7] + digits[6] + digits[8:]
    return phone


def _bad_npi(npi: str, rng: random.Random) -> str:
    """Change one digit so that the check digit no longer fits."""
    while True:
        digits = list(npi)
        i = rng.randrange(10)
        digits[i] = str((int(digits[i]) + rng.randint(1, 9)) % 10)
        candidate = "".join(digits)
        if not is_valid_npi(candidate):
            return candidate


# ------------------------------------------------------------------ field by field


def _first_name(first: str, tier: str, rng: random.Random) -> str:
    """The first name as a source of this tier writes it."""
    roll = rng.random()
    nicknames = _ALIASES.get(first.lower())
    if tier == "A":
        return first
    if roll < 0.18 and nicknames:
        return rng.choice(nicknames)
    if roll < 0.30:
        return first[:1] + "."
    if tier == "C" and roll < 0.36:
        return ""
    if tier == "C" and roll < 0.44:
        return _typo(first, rng)
    return first


def _last_name(
    person: Provider, tier: str, noise: NoiseLevels, rng: random.Random
) -> str:
    """The surname: sometimes the old one, sometimes a typo in the messy tiers."""
    last = person.row["last_name"]
    if person.prev_last and rng.random() < noise.old_name_share:
        return person.prev_last
    if tier != "A" and "-" in last and _chance(noise.hyphen_drop_share, rng):
        return last.split("-")[0]
    if tier != "A" and not person.prev_last and rng.random() < 0.05:
        return _typo(last, rng)
    return last


_ACCENTS = {"a": "á", "e": "é", "i": "í", "o": "ó", "u": "ú"}


def _accent(text: str, rng: random.Random) -> str:
    """Put an accent on one vowel of ``text`` (unchanged if it has none)."""
    spots = [i for i, c in enumerate(text) if c.lower() in _ACCENTS and c.islower()]
    if not spots:
        return text
    i = rng.choice(spots)
    return text[:i] + _ACCENTS[text[i]] + text[i + 1 :]


def _credential(credential: str, tier: str, rng: random.Random) -> str:
    """Credential, with the spelling variants of the messy tiers."""
    if tier == "A":
        return credential
    return rng.choice(_CREDENTIALS.get(credential, [credential]))


def _zip_code(code: str, tier: str, rng: random.Random) -> str:
    """ZIP: dropped sometimes in tier C, extended to ZIP+4 sometimes in tier B."""
    if tier == "C" and rng.random() >= 0.8:
        return ""
    if tier == "B" and rng.random() < 0.3:
        return f"{code}-{rng.randint(1000, 9999)}"
    return code


def _address_fields(
    site: Row, tier: str, noise: NoiseLevels, rng: random.Random
) -> Row:
    """Street, suite, city, ZIP and phone of one site, written for a tier."""
    street = site["practice_address"]
    if tier != "A" and rng.random() >= 0.5:
        street = _abbreviate(street)
    if tier == "C" and rng.random() < 0.25:
        street = street.upper()
    city = site["city"]
    if tier == "C" and rng.random() >= 0.95:
        city = city.upper()
    if _chance(noise.blank_city_share[tier], rng):
        city = ""
    keep_suite = tier == "A" or rng.random() < 0.7
    return {
        "address": street,
        "suite": site["practice_suite"] if keep_suite else "",
        "city": city,
        "state": site["state"],
        "zip": _zip_code(site["zip"], tier, rng),
        "phone": _phone_format(site["phone"], tier, rng),
    }


def _name_fields(
    person: Provider, tier: str, noise: NoiseLevels, rng: random.Random
) -> Row:
    """First, middle, last, suffix and credential, written for a tier."""
    row = person.row
    keep_suffix = tier == "A" or rng.random() < 0.6
    value = 0.3 if tier == "B" else 0
    keep_middle = rng.random() < (0.7 if tier == "A" else value)
    names = {
        "first_name": _first_name(row["first_name"], tier, rng),
        "middle_name": row["middle_name"] if keep_middle else "",
        "last_name": _last_name(person, tier, noise, rng),
        "suffix": row["suffix"] if keep_suffix else "",
        "credential": _credential(row["credential"], tier, rng),
    }
    if _chance(noise.accent_share[tier], rng):
        key = rng.choice(["first_name", "last_name"])
        names[key] = _accent(names[key], rng)
    if _chance(noise.name_combined_share[tier], rng):
        names["last_name"] = f"{names['last_name']}, {names['first_name']}"
        names["first_name"] = ""
    elif _chance(noise.name_swap_share[tier], rng):
        names["first_name"], names["last_name"] = (
            names["last_name"],
            names["first_name"],
        )
    return names


def _npi_field(
    person: Provider,
    tier: str,
    everyone: Sequence[Provider],
    noise: NoiseLevels,
    rng: random.Random,
) -> tuple[str, str]:
    """The NPI the record carries and how it relates to the truth."""
    if rng.random() < noise.npi_present[tier]:
        other = rng.choice(everyone)
        if rng.random() < noise.wrong_owner_share and other is not person:
            return other.npi, "wrong_owner"
        return person.npi, "valid"
    if rng.random() < noise.invalid_share:
        return _bad_npi(person.npi, rng), "invalid_checksum"
    return "", "missing"


def _source_date(rng: random.Random, as_of: date) -> str:
    """
    A date from 2021 to 2026, never after ``as_of``.

    It always makes the same three draws, so the dates are the only thing a different
    ``as_of`` changes. A pick after ``as_of`` moves back a year at a time, and stops at
    ``as_of`` itself if it reaches 2021 first.
    """
    picked = date(
        _FIRST_YEAR + rng.randint(0, 5), rng.randint(1, 12), rng.randint(1, 28)
    )
    while picked > as_of and picked.year > _FIRST_YEAR:
        picked = picked.replace(year=picked.year - 1)
    return min(picked, as_of).isoformat()


# ------------------------------------------------------------------ providers


def _check_registry(registry: pd.DataFrame) -> list[Row]:
    """The registry rows as dicts, or ``SynthError`` if it cannot be used."""
    missing = [c for c in REGISTRY_COLUMNS if c not in registry.columns]
    if missing:
        raise SynthError(f"registry lacks column(s): {', '.join(missing)}")
    if registry.empty:
        raise SynthError("the registry is empty")
    return as_dicts(registry)[1]


def _check_sizes(coverage: float, hidden: int, no_npi: int, pairs: int) -> None:
    """Refuse a share outside (0, 1] or a negative count, in plain words."""
    if not 0 < coverage <= 1:
        raise SynthError(f"coverage must be above 0 and at most 1, not {coverage}")
    for name, count in (("hidden", hidden), ("no_npi", no_npi), ("pairs", pairs)):
        if count < 0:
            raise SynthError(f"{name} cannot be negative, not {count}")


def _natural_case(people: list[Provider]) -> None:
    """Name the hard cases that the registry already contains."""
    names: dict[tuple[str, str], int] = defaultdict(int)
    sites: dict[tuple[str, str], int] = defaultdict(int)
    families: dict[tuple[str, str, str], int] = defaultdict(int)
    for p in people:
        r = p.row
        names[(r["first_name"], r["last_name"])] += 1
        sites[(r["practice_address"], r["zip"])] += 1
        families[(r["last_name"], r["practice_address"], r["zip"])] += 1
    for p in people:
        r = p.row
        if families[(r["last_name"], r["practice_address"], r["zip"])] > 1:
            p.case = "family_same_address"
        elif names[(r["first_name"], r["last_name"])] > 1:
            p.case = "same_name_diff_person"
        elif sites[(r["practice_address"], r["zip"])] > 1:
            p.case = "group_practice"


def _other_site(
    person: Provider, by_state: dict[str, list[Row]], rng: random.Random
) -> Row | None:
    """A site from another registry row in the same state with another ZIP."""
    pool = by_state[person.row["state"]]
    for _ in range(10):
        site = rng.choice(pool)
        if site["zip"] != person.row["zip"]:
            return site
    return None


def _make_moves(
    people: list[Provider], registry: list[Row], noise: NoiseLevels, rng: random.Random
) -> None:
    """Give some providers an old address that their older records still carry."""
    by_state: dict[str, list[Row]] = defaultdict(list)
    for row in registry:
        by_state[row["state"]].append(row)
    for p in rng.sample(people, round(len(people) * noise.mover_share)):
        site = _other_site(p, by_state, rng)
        if site is not None:
            p.old_site = site
            p.case = "moved" if p.case == "standard" else p.case


def _make_name_changes(
    people: list[Provider], noise: NoiseLevels, rng: random.Random
) -> None:
    """Give some otherwise ordinary providers a previous surname."""
    surnames = sorted({p.row["last_name"] for p in people})
    plain = [p for p in people if p.case in {"standard", "moved"}]
    for p in rng.sample(plain, round(len(plain) * noise.name_change_share)):
        others = [s for s in surnames if s != p.row["last_name"]]
        if others:
            p.prev_last = rng.choice(others)
            p.case = "name_change"


def _providers(
    registry: list[Row], coverage: float, noise: NoiseLevels, rng: random.Random
) -> list[Provider]:
    """The registry providers that get source records, with their hard cases."""
    count = max(1, round(len(registry) * coverage))
    people = [Provider(row) for row in rng.sample(registry, count)]
    _natural_case(people)
    _make_moves(people, registry, noise, rng)
    _make_name_changes(people, noise, rng)
    return people


# ------------------------------------------------------------------ records


def _systems(noise: NoiseLevels, rng: random.Random) -> list[tuple[str, str]]:
    """Source systems with their tiers."""
    tiers = rng.choices(
        list(noise.tier_weights), list(noise.tier_weights.values()), k=noise.systems
    )
    return [(f"SRC{i + 1:03d}", tier) for i, tier in enumerate(tiers)]


def _site_for(person: Provider, noise: NoiseLevels, rng: random.Random) -> Row:
    """The site a record shows: usually the registry's, sometimes the old one."""
    if person.old_site is not None and rng.random() < noise.old_address_share:
        return person.old_site
    return person.row


def _one_record(
    person: Provider,
    system: tuple[str, str],
    everyone: Sequence[Provider],
    noise: NoiseLevels,
    rng: random.Random,
) -> tuple[Row, str]:
    """A source record for ``person`` and the status of the NPI it carries."""
    source, tier = system
    npi, status = _npi_field(person, tier, everyone, noise, rng)
    specialty = person.row["specialty"] if tier != "C" or rng.random() < 0.8 else ""
    if _chance(noise.broad_specialty_share[tier], rng):
        specialty = specialty.split(",")[0].strip()
    record: Row = {
        "record_id": "",
        "source_system": source,
        "quality_tier": tier,
        "npi": npi,
        **_name_fields(person, tier, noise, rng),
        "specialty": specialty,
        **_address_fields(_site_for(person, noise, rng), tier, noise, rng),
        "source_date": _source_date(rng, noise.as_of),
    }
    return record, status


def _truth(person: Provider, record: Row, status: str) -> Row:
    """The answer-key row for one record."""
    return {
        "record_id": record["record_id"],
        "true_provider_id": person.provider_id,
        "true_npi": person.npi,
        "npi_status": status,
        "quality_tier": record["quality_tier"],
        "case_type": person.case,
        "true_npi_deactivated": str(person.row["status"] == "deactivated"),
    }


def _all_records(
    people: list[Provider],
    noise: NoiseLevels,
    rng: random.Random,
    *,
    systems: list[tuple[str, str]] | None = None,
    start: int = 0,
) -> tuple[list[Row], list[Row]]:
    """
    Every record, and the matching answer-key rows, before any split.

    ``systems`` fixes the source systems (drawn here when ``None``), and ``start`` is
    the number of records already written, so ids continue across chunks.
    """
    systems = _systems(noise, rng) if systems is None else systems
    records: list[Row] = []
    truth: list[Row] = []
    for person in people:
        count = rng.choices(noise.record_counts, noise.record_weights)[0]
        for system in rng.sample(systems, count):
            record, status = _one_record(person, system, people, noise, rng)
            record["record_id"] = f"R{start + len(records) + 1:06d}"
            records.append(record)
            truth.append(_truth(person, record, status))
    return records, truth


# ------------------------------------------------------------------ test splits


def _hidden_candidates(truth: list[Row], rng: random.Random) -> list[str]:
    """
    One valid-NPI record for each provider that has at least two.

    Taking only one per provider keeps a valid twin in the pool for every record that
    is hidden.
    """
    valid: dict[str, list[str]] = defaultdict(list)
    for t in truth:
        if t["npi_status"] == "valid":
            valid[t["true_provider_id"]].append(t["record_id"])
    return [rng.choice(ids) for ids in valid.values() if len(ids) >= 2]


def _split(
    records: list[Row],
    truth: list[Row],
    hidden: int,
    no_npi: int,
    rng: random.Random,
) -> tuple[list[Row], list[Row], list[Row]]:
    """Pool, hidden-NPI test and no-NPI test records."""
    candidates = _hidden_candidates(truth, rng)
    held = set(rng.sample(candidates, min(hidden, len(candidates) // 2)))
    unusable = [
        t["record_id"]
        for t in truth
        if t["npi_status"] in {"missing", "invalid_checksum"}
        and t["record_id"] not in held
    ]
    none = set(rng.sample(unusable, min(no_npi, len(unusable) // 2)))
    pool = [r for r in records if r["record_id"] not in held | none]
    hidden_rows = [{**r, "npi": ""} for r in records if r["record_id"] in held]
    none_rows = [r for r in records if r["record_id"] in none]
    return pool, hidden_rows, none_rows


# ------------------------------------------------------------------ labelled pairs


@dataclass
class _PairContext:
    """What the pair builders share."""

    by_provider: dict[str, list[Row]]
    people: dict[str, Provider]
    rng: random.Random
    pairs: list[Row]
    seen: set[frozenset[str]]


def _add_pair(ctx: _PairContext, a: Row, b: Row, case: str) -> bool:
    """Add a labelled pair of two different records unless it already exists."""
    key = frozenset((a["record_id"], b["record_id"]))
    if len(key) < 2 or key in ctx.seen:
        return False
    ctx.seen.add(key)
    same = a["_provider"] == b["_provider"]
    ctx.pairs.append(
        {
            "pair_id": "",
            "record_id_a": a["record_id"],
            "record_id_b": b["record_id"],
            "label": "match" if same else "non_match",
            "case_type": case,
        }
    )
    return True


def _groups(ctx: _PairContext, case: str, key: str) -> list[list[Provider]]:
    """Providers of one hard case grouped by a shared key, two or more each."""
    groups: dict[tuple[str, ...], list[Provider]] = defaultdict(list)
    for pid, person in ctx.people.items():
        if person.case != case or pid not in ctx.by_provider:
            continue
        r = person.row
        if key == "name":
            groups[(r["first_name"], r["last_name"])].append(person)
        elif key == "family":
            groups[(r["last_name"], r["practice_address"], r["zip"])].append(person)
        else:
            groups[(r["practice_address"], r["zip"])].append(person)
    found = [g for g in groups.values() if len(g) >= 2]
    ctx.rng.shuffle(found)
    return found


def _non_match_pairs(
    ctx: _PairContext, case: str, key: str, label: str, n: int
) -> None:
    """Pairs of records from two different providers that share a name or address."""
    for group in _groups(ctx, case, key)[:n]:
        a, b = ctx.rng.sample(group, 2)
        _add_pair(
            ctx,
            ctx.rng.choice(ctx.by_provider[a.provider_id]),
            ctx.rng.choice(ctx.by_provider[b.provider_id]),
            label,
        )


def _match_pairs(ctx: _PairContext, case: str, label: str, n: int) -> None:
    """Pairs of two records of one provider of a given case."""
    eligible = [
        pid
        for pid, person in ctx.people.items()
        if person.case == case and len(ctx.by_provider.get(pid, [])) >= 2
    ]
    ctx.rng.shuffle(eligible)
    for pid in eligible[:n]:
        a, b = ctx.rng.sample(ctx.by_provider[pid], 2)
        _add_pair(ctx, a, b, label)


def _nickname_pairs(ctx: _PairContext, n: int) -> None:
    """Pairs of one provider's records whose first names are written differently."""
    found: list[tuple[Row, Row]] = []
    for records in ctx.by_provider.values():
        for a in records:
            found.extend(
                (a, b)
                for b in records
                if a["record_id"] < b["record_id"]
                and a["first_name"] != b["first_name"]
            )
    ctx.rng.shuffle(found)
    for a, b in found[:n]:
        _add_pair(ctx, a, b, "nickname_or_initial")


def _specialty_city_pair(ctx: _PairContext, ids: list[str]) -> None:
    """Try one non-match between two providers of one specialty and city."""
    person = ctx.people[ctx.rng.choice(ids)]
    other = ctx.people[ctx.rng.choice(ids)]
    if other is person:
        return
    if other.row["specialty"] != person.row["specialty"]:
        return
    if other.row["city"] != person.row["city"]:
        return
    _add_pair(
        ctx,
        ctx.rng.choice(ctx.by_provider[person.provider_id]),
        ctx.rng.choice(ctx.by_provider[other.provider_id]),
        "same_specialty_same_city",
    )


def _messy_match_pair(ctx: _PairContext, ids: list[str]) -> None:
    """Try one match that involves a record from a tier C source."""
    records = ctx.by_provider[ctx.rng.choice(ids)]
    messy = [r for r in records if r["quality_tier"] == "C"]
    if len(records) >= 2 and messy:
        _add_pair(ctx, messy[0], ctx.rng.choice(records), "messy_source_match")


def _fill_pairs(ctx: _PairContext, n: int) -> None:
    """Fill up with same-specialty-same-city non-matches and messy-source matches."""
    ids = list(ctx.by_provider)
    for _ in range(n * 30):
        if len(ctx.pairs) >= n or not ids:
            return
        if ctx.rng.random() < 0.5:
            _specialty_city_pair(ctx, ids)
        else:
            _messy_match_pair(ctx, ids)


def _labelled_pairs(
    pool: list[Row], people: list[Provider], n: int, rng: random.Random
) -> list[Row]:
    """Up to ``n`` labelled pairs of pool records, spread over the hard cases."""
    by_provider: dict[str, list[Row]] = defaultdict(list)
    for record in pool:
        by_provider[record["_provider"]].append(record)
    ctx = _PairContext(by_provider, {p.provider_id: p for p in people}, rng, [], set())
    share = [round(n * f) for f in (0.12, 0.10, 0.12, 0.18, 0.12, 0.16)]
    _non_match_pairs(
        ctx, "same_name_diff_person", "name", "same_name_diff_person", share[0]
    )
    _non_match_pairs(
        ctx, "family_same_address", "family", "family_same_address", share[1]
    )
    _non_match_pairs(
        ctx, "group_practice", "site", "group_practice_shared_contact", share[2]
    )
    _match_pairs(ctx, "moved", "moved_provider", share[3])
    _match_pairs(ctx, "name_change", "name_change", share[4])
    _nickname_pairs(ctx, share[5])
    _fill_pairs(ctx, n)
    rng.shuffle(ctx.pairs)
    for i, pair in enumerate(ctx.pairs[:n]):
        pair["pair_id"] = f"X{i + 1:04d}"
    return ctx.pairs[:n]


# ------------------------------------------------------------------ public API


def synthesize(
    registry: pd.DataFrame,
    *,
    seed: int = 0,
    coverage: float = 0.85,
    hidden: int = 400,
    no_npi: int = 300,
    pairs: int = 500,
    noise: NoiseLevels | None = None,
) -> Dataset:
    """
    Write source records, test sets and answer keys for a registry.

    Args:
        registry: Rows in the ``npi_registry.csv`` layout, for example from
            ``read_nppes``. It is returned unchanged in the dataset.
        seed: Same registry and seed give the same dataset.
        coverage: Share of registry providers that get source records. The rest stay
            in the registry only, as the providers no source system has seen.
        hidden: Records to hold out with their NPI blanked (capped at half of the
            records that qualify, so a pool is left).
        no_npi: Records to hold out that never had a usable NPI (same cap).
        pairs: Labelled pairs to build for the trained matchers.
        noise: How messy the records are; ``NoiseLevels()`` by default.

    Returns:
        A ``Dataset`` with the seven tables.

    Raises:
        SynthError: The registry is empty or lacks a column, or a size is out of range.
    """
    _check_sizes(coverage, hidden, no_npi, pairs)
    rows = _check_registry(registry)
    noise = noise or NoiseLevels()
    rng = random.Random(seed)  # noqa: S311  (reproducible noise, not security)
    people = _providers(rows, coverage, noise, rng)
    records, truth = _all_records(people, noise, rng)
    tagged = [
        {**r, "_provider": t["true_provider_id"]}
        for r, t in zip(records, truth, strict=True)
    ]
    pool_t, hidden_t, none_t = _split(tagged, truth, hidden, no_npi, rng)
    key = {t["record_id"]: t for t in truth}
    pair_rows = _labelled_pairs(pool_t, people, pairs, rng)

    def strip(rows_: list[Row]) -> pd.DataFrame:
        return rows_to_frame(
            SOURCE_COLUMNS, [{c: r[c] for c in SOURCE_COLUMNS} for r in rows_]
        )

    def answers(rows_: list[Row]) -> pd.DataFrame:
        return rows_to_frame(ANSWER_KEY_COLUMNS, [key[r["record_id"]] for r in rows_])

    return Dataset(
        npi_registry=registry,
        source_records=strip(pool_t),
        hidden_npi_test=strip(hidden_t),
        no_npi_test=strip(none_t),
        answer_key=answers(hidden_t + none_t),
        pool_truth=answers(pool_t),
        labelled_pairs=rows_to_frame(PAIR_COLUMNS, pair_rows),
    )


@dataclass(frozen=True)
class StreamSummary:
    """What ``synthesize_stream`` wrote: providers, records (all files) and chunks."""

    providers: int
    records: int
    chunks: int


def volume_noise(records_per_provider: int, *, systems: int = 600) -> NoiseLevels:
    """
    Noise levels for a volume where each provider appears in many source systems.

    About 250 million records over the roughly 8 million individual providers in
    NPPES is some 30 records each, across 600+ source databases.

    Args:
        records_per_provider: Mean records per provider (at least 1).
        systems: Number of source systems; raised if too few for the largest count.
    """
    if records_per_provider < 1:
        raise SynthError("records_per_provider must be at least 1")
    mean = records_per_provider
    shares: dict[int, float] = {}
    for count, weight in (
        (max(1, mean // 2), 0.3),
        (mean, 0.4),
        (mean + mean // 2, 0.3),
    ):
        shares[count] = shares.get(count, 0.0) + weight
    counts = tuple(sorted(shares))
    return NoiseLevels(
        systems=max(systems, max(counts) + 1),
        record_counts=counts,
        record_weights=tuple(shares[c] for c in counts),
    )


def _write_rows(
    path: Path, columns: list[str], rows: list[Row], *, first: bool
) -> None:
    """Write ``rows`` to ``path`` (with a header if ``first``), else append."""
    with path.open("w" if first else "a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=columns, extrasaction="ignore", lineterminator="\n"
        )
        if first:
            writer.writeheader()
        writer.writerows(rows)


def synthesize_stream(
    registry: pd.DataFrame,
    directory: Path,
    *,
    seed: int = 0,
    coverage: float = 0.85,
    hidden: int = 400,
    no_npi: int = 300,
    chunk_records: int = 200_000,
    noise: NoiseLevels | None = None,
) -> StreamSummary:
    """
    Write a dataset too large to hold in memory, one chunk of providers at a time.

    The records, answer keys and tests follow ``synthesize``, but each chunk is written
    and dropped, so memory depends on ``chunk_records``, not on the volume. The two test
    sets are drawn from the first chunk; every other record goes to the pool. There are
    no labelled pairs (the file has only its header), so ``ml-labelled`` cannot run.
    Source systems are fixed for the whole run.

    Args:
        registry: Rows in the ``npi_registry.csv`` layout. The volume is
            ``len(registry) * coverage`` providers times the mean records per provider
            in ``noise`` (see ``volume_noise``).
        directory: Where the seven CSV files go.
        seed: Same registry and seed give the same files.
        coverage: Share of registry providers that get source records.
        hidden: Hidden-NPI test records (as in ``synthesize``).
        no_npi: No-NPI test records (as in ``synthesize``).
        chunk_records: Records to build before writing them out.
        noise: How messy the records are; ``NoiseLevels()`` by default.

    Returns:
        The provider, record and chunk counts, also saved as ``scale_summary.json``.

    Raises:
        SynthError: A size is out of range, or a provider can have more records than
            there are source systems.
    """
    _check_sizes(coverage, hidden, no_npi, 0)
    if chunk_records < 1:
        raise SynthError(f"chunk_records must be at least 1, not {chunk_records}")
    noise = noise or NoiseLevels()
    if max(noise.record_counts) > noise.systems:
        raise SynthError("a provider can have more records than there are systems")
    rows = _check_registry(registry)
    rng = random.Random(seed)  # noqa: S311  (reproducible noise, not security)
    people = _providers(rows, coverage, noise, rng)
    systems = _systems(noise, rng)
    mean = sum(
        c * w for c, w in zip(noise.record_counts, noise.record_weights, strict=True)
    )
    step = max(1, int(chunk_records / mean))
    directory.mkdir(parents=True, exist_ok=True)
    written = chunks = 0
    for first in range(0, len(people), step):
        records, truth = _all_records(
            people[first : first + step], noise, rng, systems=systems, start=written
        )
        key = {t["record_id"]: t for t in truth}
        pool = records
        if chunks == 0:
            tagged = [
                {**r, "_provider": key[r["record_id"]]["true_provider_id"]}
                for r in records
            ]
            pool, hidden_rows, none_rows = _split(tagged, truth, hidden, no_npi, rng)
            tests = {"hidden_npi_test": hidden_rows, "no_npi_test": none_rows}
            for name, test_rows in tests.items():
                _write_rows(
                    directory / f"{name}.csv", SOURCE_COLUMNS, test_rows, first=True
                )
            held = [key[r["record_id"]] for r in hidden_rows + none_rows]
            _write_rows(
                directory / "answer_key.csv", ANSWER_KEY_COLUMNS, held, first=True
            )
        _write_rows(
            directory / "source_records.csv", SOURCE_COLUMNS, pool, first=chunks == 0
        )
        pool_truth = [key[r["record_id"]] for r in pool]
        _write_rows(
            directory / "pool_truth.csv",
            ANSWER_KEY_COLUMNS,
            pool_truth,
            first=chunks == 0,
        )
        written += len(records)
        chunks += 1
    registry.to_csv(directory / "npi_registry.csv", index=False)
    _write_rows(directory / "labelled_pairs.csv", PAIR_COLUMNS, [], first=True)
    summary = StreamSummary(providers=len(people), records=written, chunks=chunks)
    (directory / "scale_summary.json").write_text(
        json.dumps(summary.__dict__, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def write_dataset(data: Dataset, directory: Path) -> None:
    """Write the seven CSV files that ``npifinder --data-dir`` reads."""
    directory.mkdir(parents=True, exist_ok=True)
    tables = {
        "npi_registry": data.npi_registry,
        "source_records": data.source_records,
        "hidden_npi_test": data.hidden_npi_test,
        "no_npi_test": data.no_npi_test,
        "answer_key": data.answer_key,
        "pool_truth": data.pool_truth,
        "labelled_pairs": data.labelled_pairs,
    }
    for name, table in tables.items():
        table.to_csv(directory / f"{name}.csv", index=False)
