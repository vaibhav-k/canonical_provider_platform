# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
"""
Split matching into parts that give the same answers as one run.

Candidates never come from another state, so a record needs the reference rows of
its own state, and those with no state. A few facts come from the whole run: the
first names in the registry, and the NPIs that records hold.
"""

from __future__ import annotations

from collections.abc import Mapping
from math import ceil

import pandas as pd

from ..matchers import blocking_keys, narrow_blocking_keys, registry_reference
from ..normalize import prepare

Key = tuple[str, ...]


def state_keys(states: pd.Series[str]) -> pd.Series[str]:
    """States as the matchers compare them."""
    return states.fillna("").str.strip().str.upper()


def first_names(registry: pd.DataFrame) -> set[str]:
    """The first names in the registry, as the matchers compare them."""
    return {row["first"] for row in prepare(registry_reference(registry))}


def reference_for(
    state: str, registry: pd.DataFrame, pool: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    The registry and pool rows that records of ``state`` can reach, in their order.

    A blank state reaches everything. The registry also keeps the entry of every NPI
    the pool rows hold, wherever it is registered, to check candidates against.
    """
    key = state.strip().upper()
    if not key:
        return registry, pool
    near = pool[state_keys(pool["state"]).isin([key, ""])]
    held = set(near["npi"].str.strip())
    kept = state_keys(registry["state"]).isin([key, ""]) | registry["npi"].isin(held)
    return registry[kept], near


def _text_keys(keys: list[Key]) -> list[str]:
    return list(dict.fromkeys("\x1f".join(key) for key in keys))


def record_keys(records: pd.DataFrame) -> pd.DataFrame:
    """
    Return the keys under which each record looks for candidates.

    Args:
        records: Standardised records without a usable NPI.

    Returns:
        ``record_id``, ``side`` (``registry`` or ``pool``), ``key``, and ``name``:
        surname then first name, for dealing records that share keys to one task.
    """
    rows: list[tuple[str, str, str, str]] = []
    for row in prepare(records):
        name = f"{row['last']}\x1f{row['first']}"
        looks = (("registry", narrow_blocking_keys(row)), ("pool", blocking_keys(row)))
        rows += [
            (row["record_id"], side, key, name)
            for side, keys in looks
            for key in _text_keys(keys)
        ]
    return pd.DataFrame(rows, columns=pd.Index(["record_id", "side", "key", "name"]))


def row_keys(rows: pd.DataFrame, side: str) -> pd.DataFrame:
    """
    Return the keys under which each reference row can be found.

    Args:
        rows: NPPES rows (``side`` is ``registry``) or records with a usable NPI
            (``pool``).
        side: ``registry`` or ``pool``.

    Returns:
        ``position`` (of the row in ``rows``) and ``key``.
    """
    registry = side == "registry"
    found: list[tuple[int, str]] = []
    for position, row in enumerate(
        prepare(registry_reference(rows) if registry else rows)
    ):
        keys = blocking_keys(row)
        if registry:
            keys = keys + narrow_blocking_keys(row)
        found += [(position, key) for key in _text_keys(keys)]
    return pd.DataFrame(found, columns=pd.Index(["position", "key"]))


def reachable(
    records: pd.DataFrame, registry: pd.DataFrame, pool: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Cut the reference to the rows these records can be compared with.

    Scoring against the result gives what scoring against everything gives. The
    registry also keeps the entry of every NPI the pool rows hold.
    """
    wanted = record_keys(records)

    def reached(rows: pd.DataFrame, side: str) -> pd.Series[bool]:
        keys = row_keys(rows, side)
        looked = set(wanted.loc[wanted["side"] == side, "key"])
        positions = set(keys.loc[keys["key"].isin(looked), "position"])
        return pd.Series(
            [i in positions for i in range(len(rows))], index=rows.index, dtype=bool
        )

    near = pool[reached(pool, "pool")]
    held = set(near["npi"].str.strip())
    return registry[reached(registry, "registry") | registry["npi"].isin(held)], near


def buckets(counts: Mapping[str, int], per_task: int = 2000) -> dict[str, int]:
    """How many tasks each state's records are split into, at least one."""
    return {state: max(1, ceil(n / per_task)) for state, n in counts.items()}
