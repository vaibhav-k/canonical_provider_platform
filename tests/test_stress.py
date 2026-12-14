# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
"""Tests for the stress module, the confidence intervals and the tuning split."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pandas as pd
import pytest

from npifinder.evaluate import (
    choose_operating_point,
    confidence_intervals,
    decide,
    split_records,
)
from npifinder.stress import PRESETS, StressConfig, StressedData, stress_data


def _frames() -> dict[str, pd.DataFrame]:
    """Ten providers: one registry row, two pool records and one test record each."""
    npis = [f"1{i:09d}" for i in range(10)]
    registry = pd.DataFrame(
        {
            "npi": npis,
            "first_name": [f"First{i}" for i in range(10)],
            "last_name": [f"Surname{i}" for i in range(10)],
            "practice_address": [f"{100 + i} Oak St" for i in range(10)],
            "practice_suite": [""] * 10,
            "zip": [f"7000{i}" for i in range(10)],
            "phone": [f"555-010{i}" for i in range(10)],
        }
    )
    pool = pd.DataFrame(
        {
            "record_id": [f"P{i}{j}" for i in range(10) for j in range(2)],
            "npi": [n for n in npis for _ in range(2)],
        }
    )
    test = pd.DataFrame(
        {
            "record_id": [f"T{i}" for i in range(10)],
            "first_name": [f"First{i}" for i in range(10)],
            "last_name": [f"Surname{i}" for i in range(10)],
            "address": [f"{100 + i} Oak St" for i in range(10)],
            "suite": [""] * 10,
            "phone": [f"555-010{i}" for i in range(10)],
            "npi": [""] * 10,
        }
    )
    key = pd.DataFrame({"record_id": test["record_id"], "true_npi": npis})
    return {"registry": registry, "pool": pool, "test": test, "key": key}


def _run(config: StressConfig, seed: int = 0) -> StressedData:
    """Apply ``config`` to the small fixture."""
    f = _frames()
    return stress_data(
        config,
        registry=f["registry"],
        pool=f["pool"],
        tests={"test": f["test"]},
        answer_key=f["key"],
        seed=seed,
    )


def test_no_stress_changes_nothing() -> None:
    """The ``none`` preset returns the data as it came; all is recoverable."""
    f = _frames()
    out = _run(PRESETS["none"])
    assert out.registry.equals(f["registry"])
    assert out.pool.equals(f["pool"])
    assert out.tests["test"].equals(f["test"])
    assert out.recoverable == 1.0


def test_removing_providers_from_registry_and_pool_lowers_the_ceiling() -> None:
    """Without the registry row or any pool NPI, a record can no longer be recovered."""
    out = _run(StressConfig(registry_missing=1.0, pool_orphaned=0.5))
    assert out.registry.empty
    assert out.pool["npi"].eq("").sum() == 10  # half the providers x two records
    assert out.recoverable == 0.5


def test_a_stale_registry_row_keeps_the_name_but_not_the_address() -> None:
    """Stale rows look like a provider who moved since the registry was built."""
    f = _frames()
    out = _run(StressConfig(registry_stale=1.0))
    # With every provider stale there are no donors, so nothing can change.
    assert out.registry.equals(f["registry"])
    half = _run(StressConfig(registry_stale=0.5))
    changed = half.registry["practice_address"] != f["registry"]["practice_address"]
    assert changed.sum() == 5
    assert half.registry["last_name"].equals(f["registry"]["last_name"])


def test_typos_and_blanking_change_only_test_records() -> None:
    """Names get one typo and contact fields are emptied, on the test file only."""
    f = _frames()
    out = _run(StressConfig(typo_rate=1.0, blank_contact_rate=1.0))
    test = out.tests["test"]
    assert (test["last_name"] != f["test"]["last_name"]).all()
    assert test["phone"].eq("").all()
    assert test["address"].eq("").all()
    assert out.registry.equals(f["registry"])


def test_the_same_seed_gives_the_same_damage() -> None:
    """Runs are repeatable, and a different seed picks different records."""
    config = PRESETS["harsh"]
    a, b = _run(config, seed=3), _run(config, seed=3)
    assert a.registry.equals(b.registry)
    assert a.tests["test"].equals(b.tests["test"])
    assert not _run(config, seed=4).tests["test"].equals(a.tests["test"])


def test_confidence_interval_for_zero_errors_is_not_zero() -> None:
    """Zero wrong in 400 still leaves about 1% as a plausible wrong rate."""
    n = 400
    decided = pd.DataFrame(
        {"record_id": [str(i) for i in range(n)], "decided_npi": ["X"] * n}
    )
    key = pd.DataFrame({"record_id": decided["record_id"], "true_npi": ["X"] * n})
    row = confidence_intervals(decided, key).set_index("metric").loc["wrong_rate"]
    wrong = cast("Mapping[str, float]", row)  # a Series, read like a mapping
    assert wrong["value"] == 0.0
    assert wrong["low"] == 0.0
    assert wrong["high"] == pytest.approx(0.0095, abs=0.0005)


def test_split_is_stable_and_complete() -> None:
    """Every record lands on exactly one side, whatever the row order."""
    records = pd.DataFrame({"record_id": [f"R{i}" for i in range(200)]})
    tune, locked = split_records(records)
    assert len(tune) + len(locked) == 200
    assert set(tune["record_id"]).isdisjoint(locked["record_id"])
    assert 70 < len(tune) < 130
    shuffled = records.sample(frac=1, random_state=1)
    tune2, _ = split_records(shuffled)
    assert set(tune2["record_id"]) == set(tune["record_id"])


def test_operating_point_respects_the_wrong_rate_budget() -> None:
    """A loose setting that makes a wrong merge is skipped while a safe one exists."""
    predictions = pd.DataFrame(
        {
            "record_id": ["a", "b", "c", "d"],
            "predicted_npi": ["1", "2", "9", "4"],
            "score": [0.99, 0.99, 0.80, 0.99],
            "margin": [0.5, 0.5, 0.5, 0.5],
            "method": ["m"] * 4,
        }
    )
    key = pd.DataFrame({"record_id": list("abcd"), "true_npi": ["1", "2", "3", "4"]})
    point = choose_operating_point(predictions, key, max_wrong_rate=0.0)
    assert point.wrong_rate == 0.0
    assert point.threshold > 0.8
    assert point.correct_rate == 0.75
    assert decide(predictions, point.threshold, point.min_margin)[
        "decided_npi"
    ].tolist() == [
        "1",
        "2",
        "",
        "4",
    ]


def test_cli_stress_tune_and_intervals(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The new flags run end to end on small files."""
    from npifinder.cli import main

    f = _frames()
    key = f["key"].assign(quality_tier="A", case_type="standard")
    for name, frame in {
        "source_records": f["pool"].assign(
            first_name="x", last_name="x", state="", zip=""
        ),
        "npi_registry": f["registry"],
        "answer_key": key,
        "hidden_npi_test": f["test"],
        "no_npi_test": f["test"],
    }.items():
        frame.to_csv(tmp_path / f"{name}.csv", index=False)
    main(
        [
            "--data-dir",
            str(tmp_path),
            "--approaches",
            "registry",
            "--stress",
            "mild",
            "--intervals",
            "--tune",
        ]
    )
    shown = capsys.readouterr().out
    assert "stress 'mild'" in shown
    assert "tuned on" in shown
    assert "95% intervals" in shown
