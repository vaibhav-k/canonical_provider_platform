# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
# These three checks are relaxed in this module only. Some pandas-stubs releases
# type DataFrame.copy/merge/groupby/where as Unknown, which is a stub limitation,
# not a flaw in this code; every other strict check still applies.
"""
Turn raw predictions into decisions and score them against an answer key.

Matchers always propose their best guess. This module is where the guess becomes a
decision: ``decide`` abstains when confidence is too low, ``metrics`` counts how many
records were answered and how many answers were right, and ``threshold_sweep`` shows
how those change with the threshold.

Wrong answers are the costly error (a wrong merge puts one provider's data on another),
so the key figure is ``wrong_rate``; the SOW target for it is 0.5% or less.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

import pandas as pd

from .defaults import MAX_WRONG_RATE, SWEEP_THRESHOLDS, TUNE_MARGINS


def decide(
    predictions: pd.DataFrame, threshold: float, min_margin: float
) -> pd.DataFrame:
    """
    Keep a predicted NPI only if its score and margin are high enough.

    A prediction is kept when ``score >= threshold`` and ``margin >= min_margin`` and an
    NPI was predicted. Otherwise the record is left unanswered (an empty
    ``decided_npi``): an abstention costs a manual review, a wrong NPI costs bad data.

    Args:
        predictions: Output of a matcher's ``predict``.
        threshold: Minimum score, 0 to 1. Raising it answers fewer records, more safely.
        min_margin: Minimum lead over the best different NPI. This is what keeps out
            near-ties such as a father and son at one address.

    Returns:
        A copy of ``predictions`` with a ``decided_npi`` column added.
    """
    out = predictions.copy()
    accept = (
        (out["score"] >= threshold)
        & (out["margin"] >= min_margin)
        & (out["predicted_npi"] != "")
    )
    out["decided_npi"] = out["predicted_npi"].where(accept, "")
    return out


def flag_deactivated(decided: pd.DataFrame, registry: pd.DataFrame) -> pd.DataFrame:
    """
    Mark the answers that point at a deactivated NPI.

    A deactivated NPI is still the provider's number, so the answer is not wrong, but
    whoever uses it needs to know: the record should go to review, not straight in.
    The registry's ``status`` column says which NPIs are deactivated; without one,
    nothing is flagged.

    Args:
        decided: Output of ``decide``.
        registry: The NPI registry, with ``npi`` and optionally ``status``.

    Returns:
        A copy of ``decided`` with a boolean ``npi_deactivated`` column added.
    """
    out = decided.copy()
    gone: set[str] = set()
    if "status" in registry.columns:
        mask = registry["status"].astype(str) == "deactivated"
        gone = set(registry.loc[mask, "npi"].astype(str))
    out["npi_deactivated"] = out["decided_npi"].astype(str).isin(gone)
    return out


def metrics(
    decided: pd.DataFrame, answer_key: pd.DataFrame, by: str | None = None
) -> pd.DataFrame:
    """
    Coverage, precision and error rates, optionally split by an answer-key column.

    All rates are shares of the records in the group, except ``precision``, which is a
    share of the records that were answered:

    * coverage: share of records given an NPI
    * precision: correct share of the records given an NPI
    * correct_rate: correct share of all records
    * wrong_rate: wrong NPIs as a share of all records (the costly error)
    * deactivated: how many answers carry a deactivated NPI (only when ``decided`` has
      the ``npi_deactivated`` column from ``flag_deactivated``)

    Args:
        decided: Output of ``decide``.
        answer_key: Has ``record_id`` and ``true_npi``, plus any column used for ``by``.
        by: Optional answer-key column (for example ``case_type``) to report per group.

    Returns:
        One row per group with ``group``, ``records``, ``coverage``, ``precision``,
        ``correct_rate`` and ``wrong_rate``; a single ``"all"`` row if ``by`` is None.

    Raises:
        ValueError: If a decided record has no row in the answer key. Silently dropping
            it would flatter the results.
    """
    missing = set(decided["record_id"]) - set(answer_key["record_id"])
    if missing:
        raise ValueError(
            f"{len(missing)} record_id values have no row in the answer key, "
            f"e.g. {sorted(missing)[:3]}"
        )
    merged = decided.merge(
        answer_key, on="record_id", how="inner", validate="one_to_one"
    )
    merged["assigned"] = merged["decided_npi"] != ""
    merged["correct"] = merged["assigned"] & (
        merged["decided_npi"] == merged["true_npi"].astype(str)
    )
    merged["wrong"] = merged["assigned"] & ~merged["correct"]
    groups = [(None, merged)] if by is None else list(merged.groupby(by))
    rows: list[dict[str, object]] = []
    for label, frame in groups:
        n = len(frame)
        # Plain counts from numpy arrays keep the type checker's pandas stubs out of it.
        assigned = int(frame["assigned"].to_numpy().sum())
        correct = int(frame["correct"].to_numpy().sum())
        wrong = int(frame["wrong"].to_numpy().sum())
        extra: dict[str, object] = {}
        if "npi_deactivated" in frame.columns:
            extra["deactivated"] = int(frame["npi_deactivated"].to_numpy().sum())
        rows.append(
            {
                "group": "all" if label is None else label,
                "records": n,
                "coverage": assigned / n,
                "precision": correct / assigned if assigned else float("nan"),
                "correct_rate": correct / n,
                "wrong_rate": wrong / n,
                **extra,
            }
        )
    return pd.DataFrame(rows)


def threshold_sweep(
    predictions: pd.DataFrame,
    answer_key: pd.DataFrame,
    thresholds: list[float],
    min_margin: float,
) -> pd.DataFrame:
    """
    Show how coverage and wrong_rate trade off as the threshold rises.

    Args:
        predictions: Output of a matcher's ``predict`` (not yet decided).
        answer_key: Has ``record_id`` and ``true_npi``.
        thresholds: Score thresholds to try.
        min_margin: Minimum margin, held fixed across the sweep.

    Returns:
        One row per threshold with the overall metrics at that threshold.
    """
    rows: list[dict[str, object]] = []
    for threshold in thresholds:
        result = metrics(decide(predictions, threshold, min_margin), answer_key).iloc[0]
        stats = {str(key): value for key, value in result.drop("group").items()}
        rows.append({"threshold": threshold, **stats})
    return pd.DataFrame(rows)


def outcomes(
    decided: pd.DataFrame, answer_key: pd.DataFrame
) -> list[tuple[str, bool, bool]]:
    """
    Reduce decisions to ``(record_id, answered, correct)`` triples.

    This is the plain-Python view that the intervals and the tuning step work from.

    Raises:
        ValueError: If a decided record has no row in the answer key.
    """
    truth = dict(
        zip(
            answer_key["record_id"].tolist(),
            answer_key["true_npi"].astype(str).tolist(),
            strict=True,
        )
    )
    ids: list[str] = decided["record_id"].tolist()
    npis: list[str] = decided["decided_npi"].tolist()
    unknown = [i for i in ids if i not in truth]
    if unknown:
        raise ValueError(
            f"{len(unknown)} record_id values have no row in the answer key"
        )
    return [
        (i, n != "", n != "" and n == truth[i]) for i, n in zip(ids, npis, strict=True)
    ]


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Return the 95% Wilson score interval for ``successes`` out of ``n``."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def confidence_intervals(
    decided: pd.DataFrame, answer_key: pd.DataFrame
) -> pd.DataFrame:
    """
    Give 95% intervals for coverage, correct rate and wrong rate.

    With a few hundred records, a one-point gap between two approaches is often within
    chance, and "no wrong merges seen" does not mean the true wrong rate is zero. The
    Wilson interval handles both: for 0 wrong out of 400 its upper end is about 1%,
    which is above the SOW's 0.5% target. So 0 errors on a sample this size cannot show
    that the target is met.

    Args:
        decided: Output of ``decide``.
        answer_key: Has ``record_id`` and ``true_npi``.

    Returns:
        One row per metric with ``metric``, ``value``, ``low`` and ``high``.
    """
    rows = outcomes(decided, answer_key)
    n = len(rows)
    counts = {
        "coverage": sum(a for _, a, _ in rows),
        "correct_rate": sum(c for _, _, c in rows),
        "wrong_rate": sum(a and not c for _, a, c in rows),
    }
    out: list[dict[str, object]] = []
    for metric, k in counts.items():
        low, high = wilson_interval(k, n)
        out.append(
            {"metric": metric, "value": k / n if n else 0.0, "low": low, "high": high}
        )
    return pd.DataFrame(out)


def split_records(
    records: pd.DataFrame, tune_share: float = 0.5, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split records into a tuning part and a locked test part, the same way every time.

    The split depends only on each ``record_id`` and the seed, not on row order, so it
    stays the same if the file is reordered or a few records are added.

    Args:
        records: Has a ``record_id`` column.
        tune_share: Approximate share that goes to tuning.
        seed: Changes which records land on which side.

    Returns:
        ``(tune, locked)``.
    """
    ids: list[str] = records["record_id"].tolist()
    bucket = [
        zlib.crc32(f"{seed}:{i}".encode()) % 10_000 < tune_share * 10_000 for i in ids
    ]
    mask = pd.Series(bucket, index=records.index)
    return records[mask], records[~mask]


@dataclass(frozen=True)
class OperatingPoint:
    """
    A chosen threshold and margin, with how they did on the tuning records.

    Attributes:
        threshold: Minimum score to accept.
        min_margin: Minimum lead over the best different NPI.
        correct_rate: Correct share of tuning records at this setting.
        wrong_rate: Wrong share of tuning records at this setting.
    """

    threshold: float
    min_margin: float
    correct_rate: float
    wrong_rate: float


def choose_operating_point(
    predictions: pd.DataFrame,
    answer_key: pd.DataFrame,
    *,
    thresholds: tuple[float, ...] = SWEEP_THRESHOLDS,
    margins: tuple[float, ...] = TUNE_MARGINS,
    max_wrong_rate: float = MAX_WRONG_RATE,
) -> OperatingPoint:
    """
    Pick the setting with the most correct answers whose wrong rate stays in budget.

    Run this on the tuning records only, then apply the result to the locked records,
    so the reported figures are not tuned on the data they are reported on. If no
    setting meets the budget, the one with the lowest wrong rate is returned.

    Args:
        predictions: Raw matcher output for the tuning records.
        answer_key: Has ``record_id`` and ``true_npi``.
        thresholds: Score thresholds to try.
        margins: Minimum margins to try.
        max_wrong_rate: Largest acceptable wrong rate (the SOW target is 0.5%).

    Returns:
        The chosen ``OperatingPoint``.
    """
    candidates: list[OperatingPoint] = []
    for threshold in thresholds:
        for margin in margins:
            rows = outcomes(decide(predictions, threshold, margin), answer_key)
            n = len(rows)
            right = sum(c for _, _, c in rows)
            wrong = sum(a and not c for _, a, c in rows)
            candidates.append(OperatingPoint(threshold, margin, right / n, wrong / n))
    in_budget = [c for c in candidates if c.wrong_rate <= max_wrong_rate]
    if in_budget:
        return max(in_budget, key=lambda c: (c.correct_rate, c.threshold, c.min_margin))
    return min(candidates, key=lambda c: (c.wrong_rate, -c.correct_rate))
