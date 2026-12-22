"""Whether the NPI on a record can be trusted."""

from __future__ import annotations

import pandas as pd

from ..normalize import canonical_first, norm_name, prepare
from ..npi import is_valid_npi
from ..stress import as_dicts

Row = dict[str, str]


def _agrees(record: Row, provider: Row) -> bool:
    """
    Same last name and first initial, in either order.

    A record with no first name does not disagree on it.
    """
    first = canonical_first(provider["first_name"])[:1]
    last = norm_name(provider["last_name"])
    if record["last"] == last:
        return record["first"][:1] in {"", first}
    swapped = record["first_raw"] == last
    return swapped and canonical_first(record["last"])[:1] == first


def npi_status(records: pd.DataFrame, registry: pd.DataFrame) -> pd.Series[str]:
    """
    Class each record's NPI as ``valid``, ``invalid`` or ``missing``.

    Valid means the check digit fits, the NPPES registry holds it as active, and the
    record names that provider.

    Args:
        records: Source records.
        registry: NPPES rows, with ``status`` where deactivations are known.
    """
    _, rows = as_dicts(registry)
    known = {r["npi"]: r for r in rows}
    result: list[str] = []
    for record in prepare(records):
        number = record["npi"].strip()
        provider = known.get(number)
        if not number:
            result.append("missing")
        elif (
            is_valid_npi(number)
            and provider is not None
            and provider.get("status") != "deactivated"
            and _agrees(record, provider)
        ):
            result.append("valid")
        else:
            result.append("invalid")
    return pd.Series(result, index=records.index, dtype=str)
