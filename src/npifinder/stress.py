"""
Make the synthetic data harder, so the results are not flattered by clean inputs.

The synthetic registry holds every provider with correct details, and every test
provider has other records that carry a valid NPI. Real data is messier. This module
degrades the *reference* data and the *test records* in controlled, seeded ways, and
leaves the answer key alone, so a record whose true NPI has been removed from every
reference can only be answered wrongly. The right behaviour there is to abstain.

The levers, all applied to providers that appear in the test files:

* ``registry_missing``: the provider is deleted from the registry.
* ``registry_stale``: the registry row keeps its name but gets another provider's
  address, ZIP and phone, as if the provider had moved since NPPES was updated.
* ``pool_orphaned``: the provider's other source records lose their NPI, so the pool
  has nothing to copy from.
* ``typo_rate``: a test record's surname or first name gets one typing error.
* ``blank_contact_rate``: a test record loses its phone and street.

Everything is driven by a seed, so a run can be repeated exactly.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

import pandas as pd

Rows = list[dict[str, str]]


@dataclass(frozen=True)
class StressConfig:
    """
    How much to degrade the data; each field is a share between 0 and 1.

    Attributes:
        registry_missing: Share of test providers removed from the registry.
        registry_stale: Share of the remaining test providers whose registry row gets
            a different address, ZIP and phone.
        pool_orphaned: Share of test providers whose other source records lose their
            NPI.
        typo_rate: Chance that a test record's surname, and separately its first
            name, gets one typing error.
        blank_contact_rate: Chance that a test record loses its phone and street.
    """

    registry_missing: float = 0.0
    registry_stale: float = 0.0
    pool_orphaned: float = 0.0
    typo_rate: float = 0.0
    blank_contact_rate: float = 0.0


# Named levels. "realistic" is a guess at what NPPES and a messy pool look like; it is
# a stand-in until real data is available, not a measurement of it.
PRESETS: dict[str, StressConfig] = {
    "none": StressConfig(),
    "mild": StressConfig(0.05, 0.05, 0.10, 0.05, 0.10),
    "realistic": StressConfig(0.15, 0.15, 0.30, 0.10, 0.25),
    "harsh": StressConfig(0.30, 0.30, 0.50, 0.20, 0.40),
}


@dataclass
class StressedData:
    """
    The degraded reference data and test records.

    Attributes:
        registry: Registry after removals and stale rows.
        pool: Source records after the NPIs of orphaned providers were blanked.
        tests: The test frames, keyed like the originals, after typos and blanking.
        recoverable: Share of test records whose true NPI is still in the registry or
            on a pool record. No approach can do better than this on correct rate.
    """

    registry: pd.DataFrame
    pool: pd.DataFrame
    tests: dict[str, pd.DataFrame]
    recoverable: float


def _rows(df: pd.DataFrame) -> tuple[list[str], list[list[Any]]]:
    """Return the column names and the values of a frame as plain Python lists."""
    values: list[list[Any]] = df.to_numpy(dtype=object).tolist()
    return [str(c) for c in df.columns], values


def rows_to_frame(columns: list[str], rows: Rows) -> pd.DataFrame:
    """Build a text-only frame from row dicts, keeping the column order."""
    return pd.DataFrame(rows, columns=pd.Index(columns))


def as_dicts(df: pd.DataFrame) -> tuple[list[str], Rows]:
    """Read a frame as a list of ``{column: text}`` dicts."""
    columns, values = _rows(df)
    return columns, [
        {c: str(v) for c, v in zip(columns, row, strict=True)} for row in values
    ]


def _typo(text: str, rng: random.Random) -> str:
    """Return ``text`` with one deleted, doubled, swapped or replaced letter."""
    if len(text) < 3:
        return text
    i = rng.randrange(1, len(text) - 1)
    kind = rng.choice(("delete", "double", "swap", "replace"))
    if kind == "delete":
        return text[:i] + text[i + 1 :]
    if kind == "double":
        return text[:i] + text[i] + text[i:]
    if kind == "swap":
        return text[:i] + text[i + 1] + text[i] + text[i + 2 :]
    return text[:i] + rng.choice("abcdefghijklmnopqrstuvwxyz") + text[i + 1 :]


def _pick(items: list[str], share: float, rng: random.Random) -> set[str]:
    """Choose ``share`` of ``items`` at random (rounded to the nearest item)."""
    count = round(len(items) * share)
    return set(rng.sample(items, count)) if count else set()


def _degrade_registry(
    registry: pd.DataFrame, gone: set[str], stale: set[str], rng: random.Random
) -> tuple[list[str], Rows]:
    """Remove the ``gone`` providers and give the ``stale`` ones another address."""
    columns, rows = as_dicts(registry)
    rows = [r for r in rows if r["npi"] not in gone]
    donors = [r for r in rows if r["npi"] not in stale]
    if donors:
        for row in rows:
            if row["npi"] in stale:
                donor = rng.choice(donors)
                for col in ("practice_address", "practice_suite", "zip", "phone"):
                    if col in row:
                        row[col] = donor.get(col, "")
    return columns, rows


def _degrade_test_records(
    frame: pd.DataFrame, config: StressConfig, rng: random.Random
) -> pd.DataFrame:
    """Add name typos and blank the phone and street on some test records."""
    columns, rows = as_dicts(frame)
    for row in rows:
        if rng.random() < config.typo_rate:
            row["last_name"] = _typo(row["last_name"], rng)
        if rng.random() < config.typo_rate:
            row["first_name"] = _typo(row["first_name"], rng)
        if rng.random() < config.blank_contact_rate:
            row["phone"] = row["address"] = row["suite"] = ""
    return rows_to_frame(columns, rows)


def stress_data(
    config: StressConfig,
    *,
    registry: pd.DataFrame,
    pool: pd.DataFrame,
    tests: dict[str, pd.DataFrame],
    answer_key: pd.DataFrame,
    seed: int = 0,
) -> StressedData:
    """
    Degrade the reference data and test records according to ``config``.

    Args:
        config: How much of each kind of damage to apply.
        registry: One row per NPI (``npi_registry.csv``).
        pool: Source records used as a reference pool (``source_records.csv``).
        tests: Test frames keyed by name; every record must be in ``answer_key``.
        answer_key: ``record_id`` and ``true_npi`` for each test record.
        seed: Random seed; the same seed gives the same damage.

    Returns:
        The degraded data and the share of test records that remain recoverable.
    """
    rng = random.Random(seed)  # noqa: S311  (reproducible noise, not security)
    truth = {
        str(i): str(n)
        for i, n in zip(
            answer_key["record_id"].tolist(),
            answer_key["true_npi"].tolist(),
            strict=True,
        )
    }
    ids = [str(r) for t in tests.values() for r in t["record_id"]]
    providers = sorted({truth[i] for i in ids})

    gone = _pick(providers, config.registry_missing, rng)
    stale = _pick([p for p in providers if p not in gone], config.registry_stale, rng)
    orphaned = _pick(providers, config.pool_orphaned, rng)

    reg_cols, reg_rows = _degrade_registry(registry, gone, stale, rng)
    pool_cols, pool_rows = as_dicts(pool)
    for row in pool_rows:
        if row["npi"] in orphaned:
            row["npi"] = ""
    stressed = {
        name: _degrade_test_records(frame, config, rng) for name, frame in tests.items()
    }

    reachable = {r["npi"] for r in reg_rows} | {r["npi"] for r in pool_rows if r["npi"]}
    recoverable = sum(truth[i] in reachable for i in ids) / len(ids) if ids else 0.0
    return StressedData(
        registry=rows_to_frame(reg_cols, reg_rows),
        pool=rows_to_frame(pool_cols, pool_rows),
        tests=stressed,
        recoverable=recoverable,
    )
