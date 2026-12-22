"""The columns and allowed values of every table a run produces."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from .decisions import DECISION_COLUMNS
from .match import MATCH_COLUMNS
from .pipeline import EXCEPTION_COLUMNS, Run
from .survivorship import COLUMNS

_BANDS = {"active", "unconfirmed", "historical"}
ALLOWED: dict[str, set[str]] = {
    "outcome": {"valid_npi", "match", "no_match", "needs_review", "clustered"},
    "npi_status": {"valid", "invalid", "missing"},
    "band": _BANDS,
    "change": {"new", "changed", "merged", "historical", "verified", "unmapped"},
}


class ContractError(ValueError):
    """A table does not fit its contract."""


def _check_frame(name: str, frame: pd.DataFrame, columns: Sequence[str]) -> None:
    if [str(c) for c in frame.columns] != list(columns):
        raise ContractError(f"{name} must have the columns {list(columns)}")
    for column, allowed in ALLOWED.items():
        if column in columns:
            odd = sorted(set(frame[column].astype(str)) - allowed)
            if odd:
                raise ContractError(f"{name}.{column} holds {odd}")


def check(run: Run) -> None:
    """
    Check every table of a run.

    Raises:
        ContractError: A column is missing or extra, or a value is not allowed.
    """
    _check_frame("matches", run.matches, MATCH_COLUMNS)
    _check_frame("exceptions", run.exceptions, EXCEPTION_COLUMNS)
    _check_frame("decisions", run.decisions, DECISION_COLUMNS)
    for name, columns in COLUMNS.items():
        _check_frame(name, getattr(run.canonical, name), columns)
