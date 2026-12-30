"""
Give every record one outcome: a provider, or a place in the review queue.

A usable NPI settles a record. Otherwise the matchers do, then the model for the
doubtful ones, and what nobody can place is grouped into providers without an NPI.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from ..adjudicate import judge
from ..defaults import CANDIDATES, MIN_MARGIN, THRESHOLD
from ..llm import BudgetExceededError, LLMClient
from ..matchers import (
    Candidates,
    EnsembleMatcher,
    Predictions,
    best_of,
    blocking_keys,
    ensemble_plus,
    narrow_blocking_keys,
    prediction_lookup,
    registry_reference,
)
from ..normalize import prepare
from ..scoring import (
    align_names,
    last_similarity,
    pair_score_plus,
    phone_similarity,
    street_similarity,
)
from ..settings import AdjudicatorSettings
from ..stress import as_dicts, rows_to_frame
from .ids import assign_ids, cluster_unmatched
from .npicheck import npi_status

Row = dict[str, str]

# Below this surname similarity, two surnames are different names.
_OTHER_SURNAME = 0.8
# From this street similarity, two addresses are taken as one place.
_SAME_STREET = 0.85

MATCH_COLUMNS = (
    "record_id",
    "provider_id",
    "npi",
    "npi_status",
    "outcome",
    "score",
    "confidence",
    "reason",
    "method",
    "candidates",
    # For the reviewer: candidate "npi:score" pairs, and a pick too doubtful to accept.
    "candidate_scores",
    "leaning",
)
# What scoring alone decides: the ID and the NPI status need the whole run.
SCORED_COLUMNS = tuple(
    c for c in MATCH_COLUMNS if c not in ("provider_id", "npi_status")
)


def _first_names_differ(a: Row, b: Row, names: set[str]) -> bool:
    """
    True if record ``a`` and entry ``b`` give different first names in full.

    ``names`` holds the first names in NPPES. A nickname, two swapped letters and a
    typo are the same name.
    """
    full = len(a["first_raw"]) > 1 and len(b["first_raw"]) > 1
    if not full or a["first"] == b["first"] or _swapped(a["first"], b["first"]):
        return False
    return a["first"] in names or not _one_letter_off(a["first"], b["first"])


def _one_letter_off(a: str, b: str) -> bool:
    """True if one letter inside the name is missing, added or wrong."""
    short, long = sorted((a, b), key=len)
    inside = range(1, len(long) - 1)
    if len(long) == len(short):
        at = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
        return len(at) == 1 and at[0] in inside
    return any(long[:i] + long[i + 1 :] == short for i in inside)


def _swapped(a: str, b: str) -> bool:
    """True if one name is the other with two neighbouring letters changed round."""
    if len(a) != len(b):
        return False
    at = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    return (
        len(at) == 2
        and at[1] == at[0] + 1
        and a[at[0] : at[1] + 1] == b[at[1]] + b[at[0]]
    )


def _neighbours(a: Row, b: Row) -> bool:
    """True if the house numbers differ on the same road with much the same phone."""
    numbers = bool(a["number"] and b["number"]) and a["number"] != b["number"]
    if not (numbers and phone_similarity(a, b)):
        return False
    roads = [{**row, "street": _road(row), "number": ""} for row in (a, b)]
    similarity = street_similarity(*roads)
    return similarity is not None and similarity >= _SAME_STREET


def _road(row: Row) -> str:
    """The street line without its house number."""
    return row["street"].removeprefix(row["number"]).strip()


def _same_place(a: Row, b: Row) -> bool:
    """True if the phone is the same, or the street with its house number is."""
    if a["phone"] and a["phone"] == b["phone"]:
        return True
    street = street_similarity(a, b)
    return street is not None and street >= _SAME_STREET


@dataclass
class _Scored:
    """The matchers' answers for the records without a usable NPI."""

    predictions: dict[str, tuple[str, float, float]]
    candidates: Candidates


def _score(
    rest: pd.DataFrame,
    registry: pd.DataFrame,
    pool: pd.DataFrame,
    *,
    partition_by_state: bool,
    clear: Callable[[Row, str, float, float], bool],
) -> _Scored:
    """
    Score each record against the registry and the pool, on narrow keys first.

    The broad keys share initials, so what they find in the pool grows with the number
    of records. Only a record the narrow keys leave unclear is searched again on them.
    """
    matcher = ensemble_plus(
        registry,
        pool,
        votes=True,
        registry_keys=narrow_blocking_keys,
        pool_keys=narrow_blocking_keys,
    )
    parts = [rest]
    if partition_by_state:
        columns, rows = as_dicts(rest)
        parts = [
            rows_to_frame(columns, [r for r in rows if r["state"] == state])
            for state in sorted({r["state"] for r in rows})
        ]
    scored = _Scored({}, {})
    for part in parts:
        rows_of_part = prepare(part)
        near = matcher.registry.score_rows(rows_of_part, CANDIDATES)
        first = matcher.pool.score_rows(rows_of_part, CANDIDATES)
        _combine(scored, matcher.ensemble, near, first)
        unclear = [
            r for r in rows_of_part if not clear(r, *scored.predictions[r["record_id"]])
        ]
        wider = matcher.pool.score_rows(unclear, CANDIDATES, blocking_keys)
        ids = [r["record_id"] for r in unclear]
        _combine(
            scored, matcher.ensemble, ({i: near[0][i] for i in ids}, near[1]), wider
        )
    return scored


def _combine(
    scored: _Scored,
    ensemble: EnsembleMatcher,
    registry_found: tuple[Predictions, Candidates],
    pool_found: tuple[Predictions, Candidates],
) -> None:
    """Put the two sources' results together for the records they were given."""
    predictions, candidates = registry_found
    if not predictions:
        return
    combined = ensemble.combine([predictions, pool_found[0]])
    scored.predictions.update(prediction_lookup(combined))
    mine = {i: candidates[i] for i in predictions}
    scored.candidates.update(best_of([mine, pool_found[1]], CANDIDATES))


class _Matcher:
    """Turn the scores of one record into its row."""

    def __init__(
        self,
        registry: pd.DataFrame,
        client: LLMClient | None,
        settings: AdjudicatorSettings,
        threshold: float,
        min_margin: float,
        carried: set[str],
        names: set[str] | None = None,
        *,
        check_other_states: bool = True,
    ) -> None:
        self.client = client
        self.settings = settings
        self.threshold = threshold
        self.min_margin = min_margin
        self.check_other_states = check_other_states
        self.carried = carried  # NPIs that records with a usable NPI hold
        self.deactivated = {
            row["npi"]
            for row in as_dicts(registry)[1]
            if row.get("status") == "deactivated"
        }
        self.elsewhere: dict[tuple[str, str, str], list[Row]] = {}
        self.entries: dict[str, Row] = {}
        for row in prepare(registry_reference(registry)):
            self.entries[row["npi"]] = row
            key = (row["first"], row["last"], row["phone"])
            self.elsewhere.setdefault(key, []).append(row)
        self.first_names = names or {row["first"] for row in self.entries.values()}

    def across_states(self, record: Row) -> list[str]:
        """NPIs of providers of the same name and phone registered in another state."""
        if not record["phone"]:
            return []
        key = (record["first"], record["last"], record["phone"])
        return sorted(
            r["npi"]
            for r in self.elsewhere.get(key, [])
            if r["state"] != record["state"]
        )

    def _doubtful(self, record: Row, npi: str) -> bool:
        """
        True if a high score is not enough to accept this entry without a second look.

        The score is a weighted mean, so agreeing fields can hide one that says this
        is someone else, and a record with little in it can agree on all it has.
        """
        entry = self.entries.get(npi)
        if entry is None:
            return False
        record = align_names(record, entry)
        if record["first"]:
            return _first_names_differ(record, entry, self.first_names) or _neighbours(
                record, entry
            )
        alike = last_similarity(record, entry)
        other_surname = alike is not None and alike < _OTHER_SURNAME
        return other_surname or not _same_place(record, entry)

    def _clear(self, record: Row, npi: str, score: float, margin: float) -> bool:
        """True if the rules alone can give this record the NPI."""
        if not npi or score < self.threshold or margin < self.min_margin:
            return False
        return not self._doubtful(record, npi)

    def _look_alikes(self, record: Row, options: list[tuple[str, Row]]) -> list[str]:
        """
        NPPES entries among the options that this record cannot tell apart.

        They share name, street and phone, do not state different suffixes, and tie
        for the best score against the record.
        """
        scores = {
            npi: pair_score_plus(record, self.entries[npi])
            for npi, _ in options
            if npi in self.entries and npi not in self.deactivated
        }
        best = max(scores.values(), default=0.0)
        if best < self.threshold:
            return []
        tied = [self.entries[npi] for npi, score in scores.items() if score == best]
        same = {(e["first"], e["last"], e["street"], e["phone"]) for e in tied}
        suffixes = {e["suffix"] for e in tied if e["suffix"]}
        if len(tied) < 2 or len(same) > 1 or len(suffixes) > 1:
            return []
        return [e["npi"] for e in tied]

    def _settle(self, alike: list[str]) -> Row:
        """Take the one look-alike that other records carry, or ask a person."""
        held = [npi for npi in alike if npi in self.carried]
        if len(held) == 1:
            return _row(
                "match",
                npi=held[0],
                score=1.0,
                reason="NPPES entries look alike; other records carry this NPI",
                method="record-npi",
            )
        return _row(
            "needs_review",
            reason="NPPES entries look alike and the records do not settle which",
        )

    def outcome(self, record: Row, scored: _Scored) -> Row:
        """The row of one record; a deactivated NPI is never given out."""
        row = self._placed(record, scored)
        if row["npi"] not in self.deactivated:
            return row
        options = row["candidates"].split(";") if row["candidates"] else []
        return _row(
            "needs_review",
            confidence=row["confidence"],
            reason="the matched NPI is deactivated",
            method=row["method"],
            candidates=";".join(dict.fromkeys([row["npi"], *options])),
            candidate_scores=row["candidate_scores"],
            leaning=row["npi"] if row["method"] == "adjudicator" else "",
        )

    def _placed(self, record: Row, scored: _Scored) -> Row:
        record_id = record["record_id"]
        npi, score, margin = scored.predictions[record_id]
        options = [
            (number, row)
            for number, score_, row in scored.candidates.get(record_id, [])
            if score_ >= self.settings.min_score
        ]
        listed = ";".join(number for number, _ in options)
        scores = ";".join(
            f"{number}:{score_:.4f}"
            for number, score_, _ in scored.candidates.get(record_id, [])
            if score_ >= self.settings.min_score
        )
        if self._clear(record, npi, score, margin):
            return _row("match", npi=npi, score=score, method="ensemble-vote")
        if options:
            alike = self._look_alikes(record, options)
            row = self._settle(alike) if alike else self._adjudicate(record, options)
            return row | {"candidates": listed, "candidate_scores": scores}
        away = self.across_states(record) if self.check_other_states else []
        return _other_state(away) if away else _row("clustered", method="cluster")

    def _adjudicate(self, record: Row, options: list[tuple[str, Row]]) -> Row:
        if self.client is None:
            return _row("needs_review", reason="no clear match and no model to ask")
        try:
            verdict = judge(self.client, self.settings, record, options)
        except BudgetExceededError as exc:
            return _row("needs_review", reason=str(exc))
        if verdict.npi and verdict.score >= self.threshold:
            return _row(
                "match",
                npi=verdict.npi,
                score=verdict.score,
                confidence=verdict.confidence,
                reason=verdict.reason,
                method="adjudicator",
            )
        return _row(
            "needs_review",
            confidence=verdict.confidence,
            reason=verdict.error or verdict.reason or "the model was not sure",
            method="adjudicator",
            leaning=verdict.npi,
        )


def _other_state(away: list[str]) -> Row:
    return _row(
        "needs_review",
        reason="same name and phone as a provider in another state",
        candidates=";".join(away),
    )


def _row(
    outcome: str,
    *,
    npi: str = "",
    score: float | None = None,
    confidence: str = "",
    reason: str = "",
    method: str = "",
    candidates: str = "",
    candidate_scores: str = "",
    leaning: str = "",
) -> Row:
    return {
        "npi": npi,
        "outcome": outcome,
        "score": "" if score is None else str(round(score, 4)),
        "confidence": confidence,
        "reason": reason,
        "method": method,
        "candidates": candidates,
        "candidate_scores": candidate_scores,
        "leaning": leaning,
    }


def valid_npi_row(npi: str) -> Row:
    """The row of a record whose own NPI can be trusted."""
    return _row("valid_npi", npi=npi.strip(), score=1.0, method="npi")


def in_other_states(records: pd.DataFrame, registry: pd.DataFrame) -> dict[str, Row]:
    """
    Records whose name and phone belong to a provider registered in another state.

    This is the one check that needs the whole registry. Give it the records that
    scoring left ``clustered``.

    Returns:
        Record id to the columns that replace those of its row.
    """
    matcher = _Matcher(
        registry, None, AdjudicatorSettings(), THRESHOLD, MIN_MARGIN, set()
    )
    found: dict[str, Row] = {}
    for record in prepare(records):
        away = matcher.across_states(record)
        if away:
            found[record["record_id"]] = _other_state(away)
    return found


def signatures(records: pd.DataFrame) -> list[str]:
    """
    Return what each record is compared on, as one string, in the order given.

    Records without a usable NPI that share it get the same scores and the same
    outcome, so only one of them needs scoring. It holds every normalised field but
    the record ID and the record's own NPI, which nothing compares.
    """
    return [
        "\x1f".join(v for k, v in row.items() if k not in ("record_id", "npi"))
        for row in prepare(records)
    ]


def _copies(records: pd.DataFrame) -> dict[str, str]:
    """Record ID to the ID of the first record that reads the same."""
    first: dict[str, str] = {}
    pairs = zip(records["record_id"], signatures(records), strict=True)
    return {i: first.setdefault(signature, i) for i, signature in sorted(pairs)}


def score_partition(
    records: pd.DataFrame,
    registry: pd.DataFrame,
    pool: pd.DataFrame,
    *,
    across_states: bool = True,
    carried: set[str] | None = None,
    names: set[str] | None = None,
    client: LLMClient | None = None,
    settings: AdjudicatorSettings | None = None,
    threshold: float = THRESHOLD,
    min_margin: float = MIN_MARGIN,
    partition_by_state: bool = False,
) -> pd.DataFrame:
    """
    Score records that have no usable NPI. Any part of them can be scored alone.

    Args:
        records: Records without a valid NPI.
        registry: NPPES rows these records can reach (see ``partition``).
        pool: Records with a valid NPI that these records can reach.
        across_states: Look for the same name and phone in another state. Turn it
            off when ``registry`` holds one state only, and check afterwards.
        carried: NPIs that any record of the run holds; by default those of ``pool``.
        names: First names in the whole registry; by default those of ``registry``.

    Returns:
        One row per record with ``SCORED_COLUMNS``. A record nobody can place is
        ``clustered``, to be grouped with the others like it.
    """
    if records.empty:
        return rows_to_frame(list(SCORED_COLUMNS), [])
    same = _copies(records)
    columns, rows = as_dicts(records)
    distinct = rows_to_frame(
        columns, [r for r in rows if same[r["record_id"]] == r["record_id"]]
    )
    matcher = _Matcher(
        registry,
        client,
        settings or AdjudicatorSettings(),
        threshold,
        min_margin,
        {r["npi"].strip() for r in as_dicts(pool)[1]} if carried is None else carried,
        names,
        check_other_states=across_states,
    )
    scored = _score(
        distinct,
        registry,
        pool,
        partition_by_state=partition_by_state,
        clear=matcher._clear,  # pyright: ignore[reportPrivateUsage]
    )
    placed = {
        record["record_id"]: matcher.outcome(record, scored)
        for record in sorted(prepare(distinct), key=lambda r: r["record_id"])
    }
    return rows_to_frame(
        list(SCORED_COLUMNS),
        [placed[first] | {"record_id": record_id} for record_id, first in same.items()],
    )


def match_records(
    records: pd.DataFrame,
    registry: pd.DataFrame,
    *,
    client: LLMClient | None = None,
    settings: AdjudicatorSettings | None = None,
    previous: pd.DataFrame | None = None,
    threshold: float = THRESHOLD,
    min_margin: float = MIN_MARGIN,
    partition_by_state: bool = False,
) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """
    Match every record.

    Args:
        records: Records in the source layout.
        registry: NPPES rows.
        client: The model for doubtful records; without one they go to review.
        settings: How the model is asked.
        previous: ``record_id``, ``provider_id`` and ``first_seen`` of the last run.
        threshold: Lowest score of a match.
        min_margin: Lowest lead over the next provider.
        partition_by_state: Score one state at a time, against the full pool.

    Returns:
        One row per record with ``MATCH_COLUMNS``, sorted by record id, and the
        ``(old, new)`` provider IDs that were merged.
    """
    status = npi_status(records, registry).tolist()
    columns, raw = as_dicts(records)
    by_status = dict(zip((r["record_id"] for r in raw), status, strict=True))
    valid = rows_to_frame(
        columns, [r for r in raw if by_status[r["record_id"]] == "valid"]
    )
    rest = rows_to_frame(
        columns, [r for r in raw if by_status[r["record_id"]] != "valid"]
    )
    rows: dict[str, Row] = {
        r["record_id"]: valid_npi_row(r["npi"]) for r in as_dicts(valid)[1]
    }
    scored = score_partition(
        rest,
        registry,
        valid,
        client=client,
        settings=settings,
        threshold=threshold,
        min_margin=min_margin,
        partition_by_state=partition_by_state,
    )
    rows |= {r["record_id"]: r for r in as_dicts(scored)[1]}
    loose = {i for i, r in rows.items() if r["outcome"] == "clustered"}
    groups = {i: r["npi"] for i, r in rows.items() if r["npi"]}
    if loose:
        unplaced = rows_to_frame(columns, [r for r in raw if r["record_id"] in loose])
        groups |= cluster_unmatched(unplaced, threshold=threshold)
    before = [] if previous is None else as_dicts(previous)[1]
    ids, merged = assign_ids(
        groups,
        {r["record_id"]: r["provider_id"] for r in before if r["provider_id"]},
        {r["provider_id"]: r["first_seen"] for r in before if r.get("first_seen")},
    )
    table = [
        rows[i]
        | {"record_id": i, "npi_status": by_status[i], "provider_id": ids.get(i, "")}
        for i in sorted(rows)
    ]
    return rows_to_frame(list(MATCH_COLUMNS), table), merged
