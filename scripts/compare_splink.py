"""
Cross-check our rule matching against Splink, a probabilistic record linker.

Both link the two held-out test sets (records without a usable NPI) to the registry,
with no AI, and are scored against the answer key. Splink is a test tool only and is
not a dependency of ``npifinder``::

    pip install -e ".[compare]"
    python scripts/compare_splink.py --data data

Three results are printed: Splink, our rules on the registry alone (the like-for-like
comparison), and our rules as the pipeline runs them, helped by records that hold a
valid NPI. Splink learns its weights from the data without seeing any answers.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from npifinder.canonical.match import match_records
from npifinder.matchers import registry_reference
from npifinder.normalize import prepare
from npifinder.pipeline import read_csv

# Splink column to the field of a normalised row.
_FIELDS = {
    "first_name": "first",
    "middle": "middle",
    "last_name": "last",
    "suffix": "suffix",
    "specialty": "specialty",
    "street": "street",
    "house": "number",
    "zip": "zip",
    "phone": "phone",
    "state": "state",
}
THRESHOLDS = (0.5, 0.9, 0.99)
# A lead of 1 in match weight means the best candidate is twice as likely as the next.
LEAD = 1.0
_SEED = 1


def splink_table(frame: pd.DataFrame, *, id_column: str) -> pd.DataFrame:
    """Normalise rows as our matchers do; a blank field is missing, not a mismatch."""
    rows = prepare(frame)
    table = pd.DataFrame(
        {name: [row[field] or None for row in rows] for name, field in _FIELDS.items()},
        dtype=object,
    )
    table.insert(0, "unique_id", frame[id_column].astype(str).tolist())
    return table


def splink_pairs(records: pd.DataFrame, registry: pd.DataFrame) -> pd.DataFrame:
    """
    Score every plausible record and registry pair with Splink.

    Returns:
        ``record_id``, ``npi``, ``probability`` and ``weight``, one row per pair.
    """
    # Imported here so that the rest of the script works without Splink.
    from splink import DuckDBAPI, Linker, SettingsCreator, block_on
    from splink import comparison_library as cl

    left = splink_table(records, id_column="record_id")
    right = splink_table(registry_reference(registry), id_column="npi")
    settings = SettingsCreator(
        link_type="link_only",
        comparisons=[
            cl.JaroWinklerAtThresholds("first_name", [0.92, 0.8]),
            cl.ExactMatch("middle"),
            cl.JaroWinklerAtThresholds("last_name", [0.92, 0.8]),
            cl.ExactMatch("suffix"),
            cl.ExactMatch("specialty"),
            cl.JaroWinklerAtThresholds("street", [0.92, 0.8]),
            cl.ExactMatch("house"),
            cl.ExactMatch("zip"),
            cl.LevenshteinAtThresholds("phone", [1, 2]),
        ],
        blocking_rules_to_generate_predictions=[
            block_on("state", "substr(last_name, 1, 3)"),
            block_on("state", "phone"),
            block_on("state", "zip", "house"),
            block_on("state", "first_name", "last_name"),
        ],
    )
    database = DuckDBAPI()
    linker = Linker(
        [
            database.register(left, dataset_display_name="records"),
            database.register(right, dataset_display_name="registry"),
        ],
        settings,
    )
    training = linker.training
    training.estimate_probability_two_random_records_match(
        [block_on("first_name", "last_name", "phone")], recall=0.7
    )
    training.estimate_u_using_random_sampling(max_pairs=1e6, seed=_SEED)
    for rule in (block_on("phone"), block_on("first_name", "last_name")):
        training.estimate_parameters_using_expectation_maximisation(rule)
    scored = linker.inference.predict(threshold_match_probability=0.01)
    return _as_record_pairs(scored.as_pandas_dataframe(), set(left["unique_id"]))


def _as_record_pairs(scored: pd.DataFrame, record_ids: set[str]) -> pd.DataFrame:
    """Name the two sides of Splink's pairs, whichever way round it gave them."""
    rows: list[dict[str, Any]] = []
    columns = ("unique_id_l", "unique_id_r", "match_probability", "match_weight")
    for a, b, probability, weight in zip(*(scored[c] for c in columns), strict=True):
        record, number = (a, b) if a in record_ids else (b, a)
        rows.append(
            {
                "record_id": record,
                "npi": number,
                "probability": probability,
                "weight": weight,
            }
        )
    return pd.DataFrame(rows, columns=["record_id", "npi", "probability", "weight"])


def choose(found: pd.DataFrame, *, threshold: float, lead: float) -> dict[str, str]:
    """Record id to NPI, where the best candidate is likely enough and clearly first."""
    best: dict[str, list[tuple[float, float, str]]] = {}
    for row in found.to_dict("records"):
        entry = (float(row["weight"]), float(row["probability"]), str(row["npi"]))
        best.setdefault(str(row["record_id"]), []).append(entry)
    chosen: dict[str, str] = {}
    for record, entries in best.items():
        entries.sort(reverse=True)
        weight, probability, number = entries[0]
        clear = len(entries) == 1 or weight - entries[1][0] >= lead
        if probability >= threshold and clear:
            chosen[record] = number
    return chosen


def count(chosen: dict[str, str], truth: dict[str, str]) -> dict[str, int]:
    """How many records were matched, matched wrongly and left unanswered."""
    matched = {record: npi for record, npi in chosen.items() if record in truth}
    return {
        "records": len(truth),
        "matched": len(matched),
        "wrong": sum(npi != truth[record] for record, npi in matched.items()),
        "unanswered": len(truth) - len(matched),
    }


def our_rules(records: pd.DataFrame, registry: pd.DataFrame) -> dict[str, str]:
    """Record id to NPI for the records our rules match without a model."""
    matches, _ = match_records(records, registry)
    accepted = matches[matches["outcome"] == "match"]
    return dict(zip(accepted["record_id"], accepted["npi"], strict=True))


def main() -> None:
    """Print how Splink and our rules do on the same records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, required=True, help="synthetic data folder"
    )
    parser.add_argument("--out", type=Path, help="CSV file for the results")
    args = parser.parse_args()

    def load(name: str) -> pd.DataFrame:
        return read_csv(args.data / f"{name}.csv")

    registry = load("npi_registry")
    records = pd.concat(
        [load("hidden_npi_test"), load("no_npi_test")], ignore_index=True
    )
    key = load("answer_key")
    truth = dict(zip(key["record_id"], key["true_npi"], strict=True))

    results = []
    found = splink_pairs(records, registry)
    for threshold in THRESHOLDS:
        chosen = choose(found, threshold=threshold, lead=LEAD)
        results.append({"method": f"splink {threshold}"} | count(chosen, truth))
    alone = our_rules(records, registry)
    results.append({"method": "our rules, registry only"} | count(alone, truth))
    everyone = pd.concat([load("source_records"), records], ignore_index=True)
    full = our_rules(everyone, registry)
    results.append({"method": "our rules, as run"} | count(full, truth))

    table = pd.DataFrame(results)
    print(table.to_string(index=False))
    if args.out:
        table.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
