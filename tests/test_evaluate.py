# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
"""Tests for the sweep, the operating-point choice and the tuning split."""

from __future__ import annotations

import pandas as pd
from factories import JR_NPI, VALID_NPI
from hypothesis import given
from hypothesis import strategies as st

from npifinder.evaluate import (
    choose_operating_point,
    confidence_intervals,
    decide,
    split_records,
    threshold_sweep,
)
from npifinder.matchers import PREDICTION_COLUMNS

RIGHT, WRONG = VALID_NPI, JR_NPI


def predictions(rows: list[tuple[str, str, float, float]]) -> pd.DataFrame:
    """Predictions from ``(record_id, npi, score, margin)`` tuples."""
    return pd.DataFrame(
        [(i, n, s, m, "x") for i, n, s, m in rows], columns=PREDICTION_COLUMNS
    )


def key(ids: list[str]) -> pd.DataFrame:
    """An answer key in which every record's true NPI is ``RIGHT``."""
    return pd.DataFrame({"record_id": ids, "true_npi": [RIGHT] * len(ids)})


def test_the_sweep_has_one_row_per_threshold_and_answers_fewer_as_it_rises() -> None:
    """Coverage never rises with the threshold."""
    rows = [
        ("a", RIGHT, 0.99, 0.5),
        ("b", RIGHT, 0.90, 0.5),
        ("c", WRONG, 0.80, 0.5),
        ("d", RIGHT, 0.60, 0.5),
    ]
    sweep = threshold_sweep(
        predictions(rows), key(["a", "b", "c", "d"]), [0.5, 0.7, 0.85, 0.95], 0.03
    )
    assert sweep["threshold"].tolist() == [0.5, 0.7, 0.85, 0.95]
    coverage = sweep["coverage"].tolist()
    assert coverage == sorted(coverage, reverse=True)
    assert coverage[0] == 1.0
    assert coverage[-1] == 0.25


def test_the_operating_point_takes_the_most_correct_within_budget() -> None:
    """Within budget the most correct wins; a tie goes to the stricter bar."""
    rows = [("a", RIGHT, 0.95, 0.5), ("b", RIGHT, 0.90, 0.5), ("c", WRONG, 0.80, 0.5)]
    point = choose_operating_point(
        predictions(rows), key(["a", "b", "c"]), max_wrong_rate=0.0
    )
    assert point.wrong_rate == 0.0
    assert point.correct_rate == 2 / 3
    # 0.85 and 0.9 both give 2/3 correct and no wrong answers; the stricter is chosen.
    assert point.threshold == 0.9


def test_with_nothing_inside_the_budget_the_least_wrong_setting_wins() -> None:
    """When every setting breaks the budget, fewest wrong answers, then most correct."""
    rows = [("a", WRONG, 0.99, 0.5), ("b", RIGHT, 0.60, 0.5), ("c", RIGHT, 0.99, 0.5)]
    point = choose_operating_point(
        predictions(rows),
        key(["a", "b", "c"]),
        thresholds=(0.5, 0.8),
        margins=(0.0,),
        max_wrong_rate=0.0,
    )
    # Both settings answer the wrong record (1/3 wrong); 0.5 also answers "b" correctly.
    assert point.threshold == 0.5
    assert point.wrong_rate == 1 / 3


def test_intervals_widen_when_there_are_fewer_records() -> None:
    """Ten records give a wider wrong-rate interval than a hundred, same rate."""

    def width(n: int) -> float:
        ids = [f"r{i}" for i in range(n)]
        rows = [(i, RIGHT, 0.99, 0.5) for i in ids]
        out = confidence_intervals(decide(predictions(rows), 0.85, 0.03), key(ids))
        wrong = out[out["metric"] == "wrong_rate"].iloc[0]
        return float(wrong["high"] - wrong["low"])

    assert width(10) > width(100)


@given(st.lists(st.text(min_size=1, max_size=8), min_size=2, max_size=30, unique=True))
def test_the_split_is_a_partition_that_ignores_row_order(ids: list[str]) -> None:
    """Every record lands in exactly one half, whatever order the rows come in."""
    frame = predictions([(i, RIGHT, 0.9, 0.5) for i in ids])
    tune, locked = split_records(frame, seed=1)
    assert sorted(tune["record_id"].tolist() + locked["record_id"].tolist()) == sorted(
        ids
    )
    shuffled = frame.iloc[::-1]
    tune2, _ = split_records(shuffled, seed=1)
    assert set(tune2["record_id"]) == set(tune["record_id"])
