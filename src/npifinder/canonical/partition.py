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

from ..matchers import registry_reference
from ..normalize import prepare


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


def buckets(counts: Mapping[str, int], per_task: int = 2000) -> dict[str, int]:
    """How many tasks each state's records are split into, at least one."""
    return {state: max(1, ceil(n / per_task)) for state, n in counts.items()}
