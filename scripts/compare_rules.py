"""
Score two ways of choosing a value on data in which values change on known dates.

"Newest first" is what the demo does. "Most sources first" takes the value that the
most feed groups give, and uses the date only to break a tie.

    python scripts/compare_rules.py --data data/slice --out data/changes

The holdout providers' records are placed by the answer key, so the scores are about
choosing values and are not affected by matching.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd

from npifinder.canonical import survivorship
from npifinder.canonical.changes import VALUE_FIELDS, Changed, change_values
from npifinder.canonical.evaluate import field_accuracy
from npifinder.canonical.lake import read_slice
from npifinder.canonical.pipeline import standardise
from npifinder.canonical.slice import Slice
from npifinder.synth import DEFAULT_AS_OF

LAGS = (0.0, 0.2, 0.4, 0.6)
AGES = (180, 730)  # the oldest a change can be, in days
SEEDS = range(10)
RULES = ("newest first", "most sources first")


def _most_sources(claims: list[Any]) -> tuple[Any, float]:
    """``survivorship._choose`` with agreement ranked above the date."""
    by_value: dict[str, list[Any]] = defaultdict(list)
    for claim in claims:
        by_value[claim.value].append(claim)

    def rank(value: str) -> tuple[bool, int, str]:
        said = by_value[value]
        groups = len({c.group for c in said})
        return any(c.verified for c in said), groups, max(c.day for c in said)

    value = max(sorted(by_value), key=rank)
    said = by_value[value]
    share = len({c.group for c in said}) / len({c.group for c in claims})
    best = max(sorted(said, key=lambda c: c.system), key=lambda c: (c.verified, c.day))
    return best, share


def _tables(data: Slice, made: Changed, rule: str) -> survivorship.Canonical:
    """The canonical tables of the holdout providers, under one rule."""
    providers = {f"P{npi}" for npi in made.holdout["npi"]}
    key = data.answer_key[data.answer_key["true_provider_id"].isin(providers)]
    matches = key.rename(columns={"true_provider_id": "provider_id", "true_npi": "npi"})
    records = made.records[made.records["record_id"].isin(set(key["record_id"]))]
    swap = (
        patch.object(survivorship, "_choose", _most_sources)
        if rule == RULES[1]
        else nullcontext()
    )
    with swap:
        return survivorship.survive(
            standardise(records, data.taxonomy),
            matches[["record_id", "provider_id", "npi"]],
            data.verified,
            data.feeds,
            None,
            DEFAULT_AS_OF,
            taxonomy=data.taxonomy,
        )


def _make(
    data: Slice, lag: float, within_days: int, seed: int, move_share: float = 0.0
) -> Changed:
    return change_values(
        data.records,
        data.holdout,
        data.answer_key,
        data.feeds,
        as_of=DEFAULT_AS_OF,
        lag=lag,
        within_days=within_days,
        seed=seed,
        move_share=move_share,
    )


def _count(data: Slice, made: Changed) -> list[dict[str, object]]:
    """Right and total values per rule, field, and whether the value changed."""
    found: list[dict[str, object]] = []
    site = made.holdout["npi"] + "|" + made.holdout["address"]
    for rule in RULES:
        tables = _tables(data, made, rule)
        for field in VALUE_FIELDS:
            log = made.changes[made.changes["field"] == field]
            changed = site.isin(set(log["npi"] + "|" + log["address"]))
            for kind, part in (("changed", changed), ("unchanged", ~changed)):
                truth = made.holdout[part & (made.holdout[field] != "")]
                share = field_accuracy(tables, truth)[field]
                found.append(
                    {
                        "rule": rule,
                        "value": kind,
                        "right": round(share * len(truth)),
                        "total": len(truth),
                    }
                )
    return found


def _sweep(data: Slice) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for age in AGES:
        for lag in LAGS:
            for seed in SEEDS:
                made = _make(data, lag, age, seed)
                found = _count(data, made)
                rows += [{"age": age, "lag": lag} | r for r in found]
            print(f"done: changes up to {age} days old, lag {lag:.0%}", file=sys.stderr)
    totals = pd.DataFrame(rows).groupby(["age", "lag", "value", "rule"], sort=False)
    sums = totals[["right", "total"]].sum()
    return (sums["right"] / sums["total"]).rename("share right").reset_index()


def _write(data: Slice, source: Path, out: Path) -> None:
    """Save one data set, ready for the pipeline, with its list of changes."""
    made = _make(data, lag=0.2, within_days=730, seed=0, move_share=0.2)
    out.mkdir(parents=True, exist_ok=True)
    for path in source.glob("*.csv"):
        shutil.copyfile(path, out / path.name)
    made.records.to_csv(out / "records.csv", index=False)
    made.holdout.to_csv(out / "holdout.csv", index=False)
    made.changes.to_csv(out / "changes.csv", index=False)


def main() -> None:
    """Write the data set and the scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="folder from slice")
    parser.add_argument("--out", type=Path, required=True, help="folder to write")
    args = parser.parse_args()
    data = read_slice(args.data)
    _write(data, args.data, args.out)
    scores = _sweep(data)
    scores.to_csv(args.out / "rule_scores.csv", index=False)
    table = scores.pivot_table(
        index=["age", "lag", "value"], columns="rule", values="share right"
    )
    print(table.to_string(float_format="{:.1%}".format))


if __name__ == "__main__":
    main()
