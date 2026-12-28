"""The Splink cross-check picks and counts matches the same way every time."""

from __future__ import annotations

import importlib.util
import random
from pathlib import Path
from types import ModuleType

import pandas as pd
import pytest
from canonical.registries import npi

from npifinder.synth import synthesize

SCRIPT = Path(__file__).parents[1] / "scripts" / "compare_splink.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("compare_splink", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load()


def pairs(*rows: tuple[str, str, float, float]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["record_id", "npi", "probability", "weight"])


def test_the_best_candidate_above_the_threshold_is_chosen() -> None:
    found = pairs(("R1", "A", 0.99, 9.0), ("R1", "B", 0.20, -2.0))

    assert script.choose(found, threshold=0.9, lead=1.0) == {"R1": "A"}


@pytest.mark.parametrize(
    "found",
    [
        pairs(("R1", "A", 0.80, 2.0)),
        pairs(("R1", "A", 0.99, 9.0), ("R1", "B", 0.99, 8.5)),
    ],
    ids=["below the threshold", "a close rival"],
)
def test_a_doubtful_record_is_left_unanswered(found: pd.DataFrame) -> None:
    assert script.choose(found, threshold=0.9, lead=1.0) == {}


def test_counts_separate_wrong_matches_from_missed_ones() -> None:
    truth = {"R1": "A", "R2": "B", "R3": "C"}

    counted = script.count({"R1": "A", "R2": "X"}, truth)

    assert counted == {"records": 3, "matched": 2, "wrong": 1, "unanswered": 1}


def test_blank_fields_are_missing_values_to_splink() -> None:
    record = {"record_id": "R1", "first_name": "Ann", "last_name": "Lee", "state": "TX"}

    table = script.splink_table(pd.DataFrame([record]), id_column="record_id")

    assert table.loc[0, "unique_id"] == "R1"
    assert table.loc[0, "last_name"] == "lee"
    assert table.loc[0, "phone"] is None


def _registry(size: int) -> pd.DataFrame:
    rng = random.Random(3)  # noqa: S311 - test data, not secrets
    firsts = ["Ann", "Raj", "Luis", "Mei", "Omar", "Sara", "Ivan", "Nia"]
    lasts = ["Lee", "Shah", "Cruz", "Chen", "Haddad", "Novak", "Okafor", "Berg"]
    roads = ["Oak Street", "Elm Avenue", "Pine Road", "Lake Drive"]
    return pd.DataFrame(
        [
            {
                "npi": npi(i),
                "first_name": rng.choice(firsts),
                "middle_name": rng.choice(["", "A", "J", "M"]),
                "credential": "MD",
                "practice_suite": "",
                "status": "active",
                "last_name": rng.choice(lasts) + rng.choice(["", "son", "berg", "ez"]),
                "suffix": "",
                "specialty": rng.choice(["Cardiology", "Pediatrics", "Dermatology"]),
                "practice_address": f"{rng.randint(1, 9999)} {rng.choice(roads)}",
                "city": "Austin",
                "state": "TX",
                "zip": f"787{rng.randint(0, 99):02d}",
                "phone": f"512{rng.randint(2000000, 9999999)}",
            }
            for i in range(size)
        ]
    )


def test_splink_links_records_to_their_registry_entry() -> None:
    pytest.importorskip("splink")
    data = synthesize(_registry(600), seed=1, hidden=100, no_npi=50, pairs=10)
    records = data.hidden_npi_test
    truth = dict(
        zip(data.answer_key["record_id"], data.answer_key["true_npi"], strict=True)
    )

    found = script.splink_pairs(records, data.npi_registry)
    counted = script.count(script.choose(found, threshold=0.9, lead=1.0), truth)

    assert counted["matched"] > counted["records"] * 0.5
    assert counted["wrong"] < counted["matched"] * 0.1


def test_our_rules_are_scored_on_the_same_records() -> None:
    data = synthesize(_registry(600), seed=1, hidden=100, no_npi=50, pairs=10)
    records = data.hidden_npi_test

    found = script.our_rules(records, data.npi_registry)

    assert found
    assert set(found) <= set(records["record_id"])
