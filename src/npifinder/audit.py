"""
The audit trail for a matching run.

Every record gets one row saying what the app answered, why it did or did not answer,
and which run, settings and registry version that came from, so any decision can be
explained later. A run also gets a small summary, and ``compare_runs`` checks it
against the previous run to catch drift (a registry that changed, an input feed that
got worse) before anyone reads the individual answers.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import cast

import pandas as pd

from . import __version__
from .stress import as_dicts

AuditRow = dict[str, str]
Summary = dict[str, object]

AUDIT_COLUMNS = [
    "run_id",
    "record_id",
    "predicted_npi",
    "score",
    "margin",
    "outcome",
    "reason",
    "final_npi",
]
# Reasons a record goes to a person, in the order they are checked.
REASONS = ("deactivated_npi", "no_candidate", "low_score", "low_margin")
# A change in a rate between two runs larger than this is reported.
MAX_SHIFT = 0.05


@dataclass(frozen=True)
class RunInfo:
    """What a run was made with; written next to its audit rows as ``manifest.json``."""

    run_id: str
    started: str
    approach: str
    threshold: float
    min_margin: float
    registry_rows: int
    registry_sha256: str
    package_version: str
    model: str


@dataclass(frozen=True)
class Alert:
    """A metric that moved more than expected between two runs."""

    metric: str
    message: str

    def __str__(self) -> str:
        return f"{self.metric}: {self.message}"


def fingerprint(registry: pd.DataFrame) -> str:
    """
    A short, order-independent hash of the registry's content.

    Two runs with the same fingerprint matched against the same registry, so a change
    in results between them is not down to the data it was matched against.
    """
    columns, rows = as_dicts(registry)
    lines = sorted("|".join(row[c] for c in columns) for row in rows)
    digest = hashlib.sha256("\n".join([",".join(columns), *lines]).encode())
    return digest.hexdigest()


def new_run(
    approach: str,
    threshold: float,
    min_margin: float,
    registry: pd.DataFrame,
    *,
    model: str = "",
    now: datetime | None = None,
    taken: Collection[str] = (),
) -> RunInfo:
    """
    Describe a run that starts now (``model`` names the AI deployment, if any).

    ``taken`` lists run ids already in use; a number is added to the new id if the
    same second and registry would otherwise repeat one.
    """
    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    sha = fingerprint(registry)
    base = f"{moment:%Y%m%d-%H%M%S}-{sha[:6]}"
    run_id, n = base, 1
    while run_id in taken:
        n += 1
        run_id = f"{base}-{n}"
    return RunInfo(
        run_id=run_id,
        started=moment.isoformat(timespec="seconds"),
        approach=approach,
        threshold=threshold,
        min_margin=min_margin,
        registry_rows=len(registry),
        registry_sha256=sha,
        package_version=__version__,
        model=model,
    )


def _reason(row: dict[str, str], run: RunInfo) -> str:
    """Why this record was answered, or the first check that sent it to a person."""
    if row["decided_npi"] and row["npi_deactivated"] == "True":
        return "deactivated_npi"
    if row["decided_npi"]:
        return "accepted"
    if not row["predicted_npi"]:
        return "no_candidate"
    if float(row["score"]) < run.threshold:
        return "low_score"
    return "low_margin"


def audit_rows(decided: pd.DataFrame, run: RunInfo) -> list[AuditRow]:
    """
    One audit row per decided record.

    An answer that points at a deactivated NPI goes to review rather than straight in,
    so ``final_npi`` is empty for it until a person looks.

    Args:
        decided: Output of ``evaluate.decide`` followed by ``flag_deactivated``.
        run: The run these decisions belong to.
    """
    out: list[AuditRow] = []
    for row in as_dicts(decided)[1]:
        reason = _reason(row, run)
        accepted = reason == "accepted"
        out.append(
            {
                "run_id": run.run_id,
                "record_id": row["record_id"],
                "predicted_npi": row["predicted_npi"],
                "score": f"{float(row['score']):.4f}",
                "margin": f"{float(row['margin']):.4f}",
                "outcome": "accepted" if accepted else "review",
                "reason": reason,
                "final_npi": row["decided_npi"] if accepted else "",
            }
        )
    return out


def summarise(rows: list[AuditRow]) -> Summary:
    """Counts and rates for one run, small enough to compare with the last one."""
    n = len(rows)
    reasons: dict[str, int] = {}
    for row in rows:
        reasons[row["reason"]] = reasons.get(row["reason"], 0) + 1
    accepted = [float(r["score"]) for r in rows if r["outcome"] == "accepted"]
    return {
        "records": n,
        "accepted": len(accepted),
        "review": n - len(accepted),
        "accepted_share": len(accepted) / n if n else 0.0,
        "mean_score_accepted": (
            round(sum(accepted) / len(accepted), 4) if accepted else 0.0
        ),
        "reasons": dict(sorted(reasons.items())),
    }


def _share(summary: Summary, reason: str) -> float:
    """The share of records with ``reason`` in a summary."""
    reasons = cast("dict[str, int]", summary["reasons"])
    records = _rate(summary, "records")
    return reasons.get(reason, 0) / records if records else 0.0


def _rate(summary: Summary, key: str) -> float:
    """A numeric entry of a summary, as a float."""
    value = summary[key]
    return float(value) if isinstance(value, int | float) else 0.0


def compare_runs(
    current: Summary, previous: Summary, max_shift: float = MAX_SHIFT
) -> list[Alert]:
    """
    Report the rates that moved by more than ``max_shift`` since the previous run.

    A fall in the accepted share, or a rise in records with no candidate, usually means
    the input or the registry changed, not that the app got worse; either way someone
    should look before the answers are used.
    """
    pairs = {
        "accepted_share": (
            _rate(current, "accepted_share"),
            _rate(previous, "accepted_share"),
        ),
        "no_candidate_share": (
            _share(current, "no_candidate"),
            _share(previous, "no_candidate"),
        ),
        "deactivated_share": (
            _share(current, "deactivated_npi"),
            _share(previous, "deactivated_npi"),
        ),
    }
    return [
        Alert(
            metric,
            f"moved from {before:.3f} to {now:.3f} (more than {max_shift:.2f})",
        )
        for metric, (now, before) in pairs.items()
        if abs(now - before) > max_shift
    ]


def write_run(root: Path, run: RunInfo, rows: list[AuditRow], summary: Summary) -> Path:
    """Write the manifest, audit rows and summary into the folder ``root/run_id``."""
    folder = root / run.run_id
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "manifest.json").write_text(json.dumps(asdict(run), indent=2) + "\n")
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    pd.DataFrame(rows, columns=pd.Index(AUDIT_COLUMNS)).to_csv(
        folder / "audit.csv", index=False
    )
    return folder
