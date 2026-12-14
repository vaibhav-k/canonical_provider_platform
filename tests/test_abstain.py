# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
"""Tests for the learned accept/abstain estimate."""

from __future__ import annotations

import pandas as pd
import pytest
from test_npifinder import VALID_NPI, registry, training_pool

from npifinder import abstain, matchers
from npifinder.abstain import FEATURES, GuardedMatcher, training_data
from npifinder.matchers import PREDICTION_COLUMNS
from npifinder.pipeline import build_matcher


def test_training_data_pairs_each_feature_row_with_a_label() -> None:
    """Every row has one value per named feature and a 0/1 label."""
    features, labels = training_data(training_pool(), registry(), size=50)
    assert len(features) == len(labels) > 0
    assert all(len(row) == len(FEATURES) for row in features)
    assert set(labels) <= {0, 1}


def test_training_data_keeps_excluded_providers_out() -> None:
    """NPIs passed as ``exclude_npis`` are never sampled, so the data shrinks."""
    everyone, _ = training_data(training_pool(), registry(), size=50)
    without, _ = training_data(
        training_pool(), registry(), size=50, exclude_npis=frozenset({VALID_NPI})
    )
    assert 0 < len(without) < len(everyone)


def _crafted(*_args: object, **_kwargs: object) -> tuple[list[list[float]], list[int]]:
    """Training data where a high first feature means the prediction is right."""
    rows = [[float(i % 2)] + [0.0] * (len(FEATURES) - 1) for i in range(40)]
    return rows, [int(r[0]) for r in rows]


def _one_sided(
    *_args: object, **_kwargs: object
) -> tuple[list[list[float]], list[int]]:
    """Training data in which every prediction was right."""
    return [[0.0] * len(FEATURES)] * 4, [1] * 4


def test_guarded_matcher_scores_are_probabilities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``score`` is a probability, ``margin`` is 1 where there is an NPI."""
    monkeypatch.setattr(abstain, "training_data", _crafted)
    matcher = GuardedMatcher(registry(), training_pool())
    record = pd.DataFrame(
        [
            {
                "record_id": "t1",
                "npi": "",
                "first_name": "Maria",
                "last_name": "Lopez",
                "suffix": "",
                "specialty": "Cardiology",
                "address": "12 Oak Street",
                "suite": "",
                "city": "Dallas",
                "state": "TX",
                "zip": "75001",
                "phone": "214-555-0101",
            }
        ]
    )
    out = matcher.predict(record)
    assert list(out.columns) == PREDICTION_COLUMNS
    assert out.loc[0, "method"] == "ensemble-guarded"
    score = float(out["score"].iloc[0])
    margin = float(out["margin"].iloc[0])
    assert 0.0 <= score <= 1.0
    assert margin == (1.0 if out["predicted_npi"].iloc[0] else 0.0)


def test_guarded_matcher_needs_both_right_and_wrong_examples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A training set with only one outcome cannot teach the classifier."""
    monkeypatch.setattr(abstain, "training_data", _one_sided)
    with pytest.raises(ValueError, match="both right and wrong"):
        GuardedMatcher(registry(), training_pool())


def test_pipeline_builds_the_guarded_approach(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``build_matcher`` knows the approach and passes the excluded NPIs on."""
    monkeypatch.setattr(abstain, "training_data", _crafted)
    matcher = build_matcher(
        "ensemble-guarded",
        training_pool(),
        registry(),
        exclude_npis=frozenset({"1000000004"}),
    )
    assert matcher.name == "ensemble-guarded"


def test_features_score_each_reference_once_per_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Building features runs the registry and pool matchers once, not twice."""
    signals = abstain.Signals(registry(), training_pool())
    calls: list[str] = []
    for matcher in (signals.registry_matcher, signals.pool_matcher):
        original = matcher.predict_rows

        def counted(
            rows: list[dict[str, str]],
            _name: str = matcher.name,
            _fn: object = original,
        ) -> pd.DataFrame:
            calls.append(_name)
            return _fn(rows)  # type: ignore[operator]

        monkeypatch.setattr(matcher, "predict_rows", counted)
    signals.table(training_pool().head(5))
    assert sorted(calls) == ["pool", "registry"]


def test_features_normalise_the_records_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Building features normalises the records once, however many matchers run."""
    signals = abstain.Signals(registry(), training_pool())
    calls: list[int] = []
    real = abstain.prepare

    def counted(df: pd.DataFrame, *args: str) -> list[dict[str, str]]:
        calls.append(len(df))
        return real(df, *args)

    monkeypatch.setattr(abstain, "prepare", counted)
    monkeypatch.setattr(matchers, "prepare", counted)
    records = training_pool().head(5)
    signals.table(records)
    assert calls == [len(records)]
