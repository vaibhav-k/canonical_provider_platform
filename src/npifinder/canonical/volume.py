# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
"""
Synthetic records at volume, for speed tests.

The records are the demo's (``slice.build_slice``), built one block of providers at a
time so that no block depends on another. The providers come from a public NPPES
registry; everything a source system says about them is made up.
"""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

from .slice import build_slice, spellings

# Providers that one block builds records for.
BLOCK_PROVIDERS = 1_000
# Keeps the seeds of one run's blocks apart from another run's.
_SEED_STEP = 1_000_003


def providers_needed(records: int, per_provider: int) -> int:
    """
    Return the providers that give at least ``records`` records.

    Raises:
        ValueError: A size is below one.
    """
    if records < 1 or per_provider < 1:
        raise ValueError("records and per_provider must be at least 1")
    return -(-records // per_provider)


def block_records(
    providers: pd.DataFrame, block: int, *, per_provider: int = 30, seed: int = 0
) -> pd.DataFrame:
    """
    Build the records of one block of providers.

    Args:
        providers: Active NPPES rows, all columns text.
        block: The number of the block; it starts every record ID.
        per_provider: Records of each provider.
        seed: The same providers, block and seed give the same records.
    """
    ordered = providers.sort_values("npi", ignore_index=True)
    records = build_slice(
        ordered,
        states=sorted(set(ordered["state"])),
        neighbour_zips=(),
        providers=len(ordered),
        records_per_provider=per_provider,
        seed=seed * _SEED_STEP + block,
    ).records
    records["record_id"] = f"B{block}-" + records["record_id"]
    return records


def taxonomy_for(specialties: Iterable[str]) -> dict[str, str]:
    """
    Return every spelling the records can use, mapped to its standard name.

    Some source systems give only the broad specialty, the part before the comma.
    """
    full = set(specialties) - {""}
    standards = full | {name.split(",")[0] for name in full}
    return {
        spelled: standard
        for standard in sorted(standards)
        for spelled in spellings(standard)
    }
