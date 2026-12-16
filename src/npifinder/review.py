"""
The human review workflow.

A run leaves some records unanswered because the app was not sure. ``review_queue``
turns those into a table a person can open in a spreadsheet: the record, the best
candidates in plain words, and empty columns to fill in. ``apply_reviews`` checks what
came back and produces the final answer for every record.

The queue can also include a random spot check of answers the app *did* accept. A
person confirms or corrects them, which gives an unbiased estimate of how often an
accepted answer is wrong (``spot_check_estimate``), the number the 0.5% target is
about. Reviewed records are kept as labels (``merge_labels``) that can later serve as a
real answer key.
"""

from __future__ import annotations

import random

import pandas as pd

from .audit import AuditRow
from .evaluate import wilson_interval
from .matchers import Candidates
from .npi import is_valid_npi
from .stress import as_dicts

Row = dict[str, str]

# What the reviewer writes in ``chosen_npi`` when the provider is not in the registry.
NONE = "NONE"
CANDIDATE_SLOTS = 3
_RECORD_FIELDS = (
    "first_name",
    "middle_name",
    "last_name",
    "specialty",
    "address",
    "city",
    "state",
    "zip",
    "phone",
)
_CANDIDATE_FIELDS = ("npi", "score", "name", "where")
QUEUE_COLUMNS = [
    "record_id",
    "kind",
    "reason",
    "proposed_npi",
    *_RECORD_FIELDS,
    *[
        f"cand{i}_{field}"
        for i in range(1, CANDIDATE_SLOTS + 1)
        for field in _CANDIDATE_FIELDS
    ],
    "chosen_npi",
    "reviewer",
    "note",
]
RESULT_COLUMNS = [
    "run_id",
    "record_id",
    "machine_npi",
    "final_npi",
    "source",
    "decision",
    "reviewer",
    "note",
]
LABEL_COLUMNS = ["record_id", "true_npi", "reviewer", "run_id"]
# Decisions that rest on a person's look at the record.
_LABELLED = {"matched", "no_match", "overridden", "confirmed"}


class ReviewError(ValueError):
    """The filled-in queue has entries that cannot be used."""


def _describe(npi: str, registry: dict[str, Row]) -> tuple[str, str]:
    """The provider's name and practice address as one line each, or empty."""
    row = registry.get(npi)
    if row is None:
        return "", ""
    name = " ".join(p for p in (row["first_name"], row["last_name"]) if p)
    place = f"{row['practice_address']}, {row['city']}, {row['state']} {row['zip']}"
    return name, place


def _queue_row(
    audit: AuditRow,
    kind: str,
    record: Row,
    ranked: list[tuple[str, float, dict[str, str]]],
    registry: dict[str, Row],
) -> Row:
    """One row of the queue: the record, its candidates and the blank answer fields."""
    row = dict.fromkeys(QUEUE_COLUMNS, "")
    row.update(
        {
            "record_id": audit["record_id"],
            "kind": kind,
            "reason": audit["reason"],
            "proposed_npi": audit["predicted_npi"],
        }
    )
    for field in _RECORD_FIELDS:
        row[field] = record.get(field, "")
    for slot, (npi, score, _) in enumerate(ranked[:CANDIDATE_SLOTS], start=1):
        name, place = _describe(npi, registry)
        row[f"cand{slot}_npi"] = npi
        row[f"cand{slot}_score"] = f"{score:.2f}"
        row[f"cand{slot}_name"] = name
        row[f"cand{slot}_where"] = place
    return row


def review_queue(
    audit: list[AuditRow],
    records: pd.DataFrame,
    candidates: Candidates,
    registry: pd.DataFrame,
    *,
    spot_check: int = 0,
    seed: int = 0,
) -> list[Row]:
    """
    The rows a person has to look at.

    Args:
        audit: Output of ``audit.audit_rows``.
        records: The records that were matched (original, un-normalised columns).
        candidates: Best candidates for each record (``matchers.top_across``).
        registry: The registry, for names and addresses in plain words.
        spot_check: How many accepted answers to add for a person to confirm. Capped
            at the number accepted.
        seed: Makes the spot-check sample repeatable.

    Returns:
        Every ``review`` record in audit order, then the spot checks by record id.
    """
    by_record = {r["record_id"]: r for r in as_dicts(records)[1]}
    by_npi = {r["npi"]: r for r in as_dicts(registry)[1]}

    def make(row: AuditRow, kind: str) -> Row:
        ranked = candidates.get(row["record_id"], [])
        return _queue_row(row, kind, by_record[row["record_id"]], ranked, by_npi)

    queue = [make(r, "review") for r in audit if r["outcome"] == "review"]
    accepted = sorted(
        (r for r in audit if r["outcome"] == "accepted"), key=lambda r: r["record_id"]
    )
    take = min(spot_check, len(accepted))
    rng = random.Random(seed)  # noqa: S311  (reproducible sample, not security)
    sample = rng.sample(range(len(accepted)), take)
    queue += [make(accepted[i], "spot_check") for i in sorted(sample)]
    return queue


def _problem(chosen: str, reviewer: str, known: set[str]) -> str:
    """What is wrong with one reviewed row, or an empty string."""
    if chosen.upper() == NONE:
        return "" if reviewer else "a choice needs the reviewer's name"
    if not reviewer:
        return "a choice needs the reviewer's name"
    if not is_valid_npi(chosen):
        return f"{chosen!r} is not a valid NPI"
    if chosen not in known:
        return f"{chosen} is not in the registry"
    return ""


def _reviewer_decision(accepted: bool, final: str) -> str:
    """Name what a reviewer did that differs from the machine's answer."""
    if accepted:
        return "overridden"
    return "matched" if final else "no_match"


def _decide(audit: AuditRow, queue: Row | None) -> Row:
    """The final answer for one record, given its (possibly absent) reviewed row."""
    machine = audit["predicted_npi"]
    out = {
        "run_id": audit["run_id"],
        "record_id": audit["record_id"],
        "machine_npi": machine,
        "reviewer": "",
        "note": "",
    }
    accepted = audit["outcome"] == "accepted"
    chosen = queue["chosen_npi"].strip() if queue else ""
    if queue and chosen:
        out["reviewer"], out["note"] = queue["reviewer"], queue["note"]
    if not chosen:
        final = audit["final_npi"]
        return {
            **out,
            "final_npi": final,
            "source": "machine" if accepted else "pending",
            "decision": "accepted" if accepted else "pending",
        }
    final = "" if chosen.upper() == NONE else chosen
    if accepted and final == audit["final_npi"]:
        return {**out, "final_npi": final, "source": "machine", "decision": "confirmed"}
    decision = _reviewer_decision(accepted, final)
    return {**out, "final_npi": final, "source": "reviewer", "decision": decision}


def apply_reviews(
    audit: list[AuditRow], reviewed: list[Row], registry: pd.DataFrame
) -> list[Row]:
    """
    Combine the app's answers with what the reviewers wrote.

    A blank ``chosen_npi`` leaves the record as it was: accepted answers stay, and
    review records stay blank and ``pending``. ``NONE`` says the provider is not in
    the registry. Anything else must be a valid NPI that is in the registry.

    Args:
        audit: Output of ``audit.audit_rows``.
        reviewed: The queue rows, with ``chosen_npi``, ``reviewer`` and ``note``
            filled in where a person has decided.
        registry: The registry the NPIs are checked against.

    Returns:
        One row per audited record with ``RESULT_COLUMNS``.

    Raises:
        ReviewError: Listing every row that cannot be used, so one pass fixes them all.
    """
    known = {r["npi"] for r in as_dicts(registry)[1]}
    ids = {a["record_id"] for a in audit}
    problems: list[str] = []
    by_record: dict[str, Row] = {}
    for row in reviewed:
        rid = row["record_id"]
        if rid not in ids:
            problems.append(f"{rid}: not a record of this run")
            continue
        chosen = row["chosen_npi"].strip()
        if chosen:
            issue = _problem(chosen, row["reviewer"].strip(), known)
            if issue:
                problems.append(f"{rid}: {issue}")
        by_record[rid] = row
    if problems:
        raise ReviewError("cannot use the reviews:\n" + "\n".join(problems))
    return [_decide(a, by_record.get(a["record_id"])) for a in audit]


def spot_check_estimate(reviewed: list[Row]) -> dict[str, float]:
    """
    How often a reviewed, accepted answer turned out wrong.

    Only ``spot_check`` rows with a ``chosen_npi`` count. The sample is random, so the
    rate (with its 95% Wilson interval) estimates the wrong rate of all accepted
    answers. Records sent to review are not a random sample and are left out.
    """
    done = [
        r for r in reviewed if r["kind"] == "spot_check" and r["chosen_npi"].strip()
    ]
    wrong = sum(r["chosen_npi"].strip() != r["proposed_npi"] for r in done)
    low, high = wilson_interval(wrong, len(done))
    return {
        "checked": len(done),
        "wrong": wrong,
        "wrong_rate": wrong / len(done) if done else 0.0,
        "low": low,
        "high": high,
    }


def labels_from(results: list[Row]) -> list[Row]:
    """The records a person looked at, with their true NPI (empty: no match)."""
    return [
        {
            "record_id": r["record_id"],
            "true_npi": r["final_npi"],
            "reviewer": r["reviewer"],
            "run_id": r["run_id"],
        }
        for r in results
        if r["decision"] in _LABELLED
    ]


def merge_labels(old: list[Row], new: list[Row]) -> list[Row]:
    """Combine two sets of labels; a newer decision replaces an older one."""
    merged = {r["record_id"]: r for r in old}
    merged.update({r["record_id"]: r for r in new})
    return [merged[k] for k in sorted(merged)]
