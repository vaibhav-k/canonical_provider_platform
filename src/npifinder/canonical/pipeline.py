"""One run of the whole path: match, apply decisions, build the canonical tables."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any

import pandas as pd

from ..llm import LLMClient
from ..settings import AdjudicatorSettings
from ..stress import as_dicts, rows_to_frame
from .decisions import (
    DECISION_COLUMNS,
    checked,
    decide_matches,
    facts,
    history_rows,
)
from .match import match_records
from .slice import Slice
from .survivorship import COLUMNS, Bands, Canonical, map_specialty, survive

Row = dict[str, str]

EXCEPTION_COLUMNS = ["record_id", "reason"]


@dataclass(frozen=True)
class Run:
    """
    What a run produced, and what the next one needs from it.

    Attributes:
        inputs: The data of the run; ``inputs.records`` is every record so far.
        matches: One row per record.
        canonical: The canonical tables.
        exceptions: Records that are in no provider yet, with the reason.
        summary: Counts for the run log.
        as_of: The day the run describes.
        bands: Cutoffs of the confidence bands.
        decisions: Every reviewer decision applied.
        answers: Answers of the model, so no question is paid for twice.
    """

    inputs: Slice
    matches: pd.DataFrame
    canonical: Canonical
    exceptions: pd.DataFrame
    summary: dict[str, int | float]
    as_of: date
    bands: Bands
    decisions: pd.DataFrame
    answers: dict[str, dict[str, Any]] = field(
        default_factory=dict[str, dict[str, Any]]
    )


class RememberingClient:
    """Ask the model each question once, and count the questions really sent."""

    def __init__(self, client: LLMClient, answers: dict[str, dict[str, Any]]) -> None:
        """Answer from ``answers`` where possible, adding what ``client`` says."""
        self._client = client
        self.answers = dict(answers)
        self.calls = 0

    def choose(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        """The model's answer to this question."""
        asked = json.dumps([system, user, schema], sort_keys=True)
        key = hashlib.sha256(asked.encode()).hexdigest()
        if key not in self.answers:
            self.calls += 1
            self.answers[key] = self._client.choose(system, user, schema)
        return self.answers[key]

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Passed through; matching does not embed."""
        return self._client.embed(texts)


@dataclass
class Matched:
    """The first half of a run: every record matched and decisions applied."""

    matches: pd.DataFrame
    merged: list[tuple[str, str]]
    decisions: list[Row]
    client: RememberingClient | None
    started: float


def standardise(records: pd.DataFrame, taxonomy: dict[str, str]) -> pd.DataFrame:
    """Records with standard specialty names, so that spelling does not split them."""
    columns, rows = as_dicts(records)
    for row in rows:
        row["specialty"] = map_specialty(row["specialty"], taxonomy)
    return rows_to_frame(columns, rows)


def _history_of(previous: Run | None) -> pd.DataFrame | None:
    """The record ids, provider IDs and first-seen dates of the run before."""
    if previous is None:
        return None
    seen = {
        r["provider_id"]: r["first_seen"]
        for r in as_dicts(previous.canonical.provider)[1]
    }
    rows = as_dicts(previous.matches)[1]
    return rows_to_frame(
        ["record_id", "provider_id", "first_seen"],
        [r | {"first_seen": seen.get(r["provider_id"], "")} for r in rows],
    )


def match_stage(
    inputs: Slice,
    *,
    registry: pd.DataFrame,
    client: LLMClient | None,
    previous: Run | None,
    decisions: pd.DataFrame | None,
    settings: AdjudicatorSettings | None = None,
) -> Matched:
    """Match every record and apply the match decisions."""
    started = time.perf_counter()
    known = set(registry["npi"].astype(str))
    decided = checked(decisions, known)
    remembering = None
    if client is not None:
        answers = {} if previous is None else previous.answers
        remembering = RememberingClient(client, answers)
    matches, merged = match_records(
        standardise(inputs.records, inputs.taxonomy),
        registry,
        client=remembering,
        settings=settings,
        previous=_history_of(previous),
    )
    matches = decide_matches(matches, decided, inputs.records)
    return Matched(matches, merged, decided, remembering, started)


def build(
    records: pd.DataFrame,
    matches: pd.DataFrame,
    inputs: Slice,
    previous_lineage: pd.DataFrame | None,
    as_of: date,
    bands: Bands,
    decided: list[Row],
    registry: pd.DataFrame,
) -> Canonical:
    """``survive`` with the inputs of a run."""
    return survive(
        records,
        matches,
        inputs.verified,
        inputs.feeds,
        previous_lineage,
        as_of,
        bands,
        taxonomy=inputs.taxonomy,
        decisions=facts(decided),
        registry_names={r["npi"]: r for r in as_dicts(registry)[1]},
    )


def finish(
    inputs: Slice,
    matched: Matched,
    canonical: Canonical,
    *,
    previous: Run | None,
    as_of: date,
    bands: Bands,
    run_type: str,
) -> Run:
    """
    Date the providers, complete the history and count what happened.

    Raises:
        ValueError: A decision is about a fact the tables do not hold.
    """
    known = set(canonical.lineage["entity_id"].astype(str))
    for decision in facts(matched.decisions):
        if decision["entity_id"] not in known:
            raise ValueError(f"unknown fact {decision['item_id']!r}")
    seen = {}
    if previous is not None:
        seen = {
            r["provider_id"]: r["first_seen"]
            for r in as_dicts(previous.canonical.provider)[1]
        }
    columns, providers = as_dicts(canonical.provider)
    for row in providers:
        row["first_seen"] = seen.get(row["provider_id"], row["first_seen"])
    history = as_dicts(canonical.history)[1]
    history += history_rows(matched.decisions, matched.matches)
    for old, new in matched.merged:
        row = dict.fromkeys(COLUMNS["history"], "")
        row.update(entity_id=new, change="merged", old_value=old, new_value=new)
        history.append(row)
    for row in history:
        row["run_id"] = f"{as_of.isoformat()}-{run_type}"
    canonical = replace(
        canonical,
        provider=rows_to_frame(columns, providers),
        history=rows_to_frame(COLUMNS["history"], history),
    )
    rows = as_dicts(matched.matches)[1]
    outcomes = Counter(r["outcome"] for r in rows)
    summary: dict[str, int | float] = {
        "records": len(rows),
        **{
            name: outcomes[name]
            for name in ("valid_npi", "match", "no_match", "needs_review", "clustered")
        },
        "llm_calls": 0 if matched.client is None else matched.client.calls,
        "merged_ids": len(matched.merged),
        "run_seconds": round(time.perf_counter() - matched.started, 2),
    }
    exceptions = rows_to_frame(
        EXCEPTION_COLUMNS, [r for r in rows if not r["provider_id"]]
    )
    answers = {} if previous is None else previous.answers
    return Run(
        inputs=inputs,
        matches=matched.matches,
        canonical=canonical,
        exceptions=exceptions,
        summary=summary,
        as_of=as_of,
        bands=bands,
        decisions=rows_to_frame(list(DECISION_COLUMNS), matched.decisions),
        answers=answers if matched.client is None else matched.client.answers,
    )


def run_full(
    inputs: Slice,
    *,
    registry: pd.DataFrame,
    client: LLMClient | None,
    as_of: date,
    previous: Run | None = None,
    decisions: pd.DataFrame | None = None,
    bands: Bands | None = None,
    settings: AdjudicatorSettings | None = None,
) -> Run:
    """
    Run every record through matching and survivorship.

    Args:
        inputs: Records, verified feed, feed groups and specialty names.
        registry: NPPES rows.
        client: The model for doubtful records, or ``None``.
        as_of: The day the run describes.
        previous: The run before, whose IDs and history carry over.
        decisions: Every reviewer decision so far.
        bands: Cutoffs; those of ``previous``, else the defaults.
        settings: How the model is asked.
    """
    bands = bands or (previous.bands if previous else Bands())
    matched = match_stage(
        inputs,
        registry=registry,
        client=client,
        previous=previous,
        decisions=decisions,
        settings=settings,
    )
    lineage = None if previous is None else previous.canonical.lineage
    canonical = build(
        inputs.records,
        matched.matches,
        inputs,
        lineage,
        as_of,
        bands,
        matched.decisions,
        registry,
    )
    return finish(
        inputs,
        matched,
        canonical,
        previous=previous,
        as_of=as_of,
        bands=bands,
        run_type="full",
    )
