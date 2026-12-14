# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
"""Tests for building approaches by name, loading data and the learned-pair builders."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from factories import (
    VALID_NPI,
    StubClient,
    record,
    record_fields,
    registry,
    training_pool,
    write_data_dir,
)

from npifinder.abstain import Signals
from npifinder.defaults import MIN_MARGIN, THRESHOLD
from npifinder.learned import LearnedScorer, pair_features, pairs_from_labelled
from npifinder.matchers import PREDICTION_COLUMNS, ensemble_plus
from npifinder.normalize import prepare
from npifinder.pipeline import APPROACHES, build_matcher, load_data_dir, read_csv


def labelled_pairs() -> pd.DataFrame:
    """Two matches and two non-matches between the training pool's records."""
    return pd.DataFrame(
        {
            "record_id_a": ["p0", "p1", "p0", "p1"],
            "record_id_b": ["p0", "p1", "p2", "p2"],
            "label": ["match", "match", "non_match", "non_match"],
        }
    )


def test_every_offline_approach_builds_and_predicts() -> None:
    """Each approach in ``APPROACHES`` returns one row with the usual columns."""
    labelled = labelled_pairs()
    for approach in APPROACHES:
        matcher = build_matcher(
            approach, training_pool(), registry(), labelled_pairs=labelled
        )
        out = matcher.predict(record(record_id="q1"))
        assert list(out.columns) == PREDICTION_COLUMNS, approach
        assert out["record_id"].tolist() == ["q1"], approach


def test_an_unknown_approach_names_the_choices() -> None:
    """A typo is a clear error that lists what is available."""
    with pytest.raises(ValueError, match=r"Unknown approach 'regsitry'.*registry"):
        build_matcher("regsitry", training_pool(), registry())


def test_an_unknown_model_is_rejected_before_training() -> None:
    """``ml-*`` approaches check the classifier name first."""
    with pytest.raises(ValueError, match="Unknown model"):
        build_matcher(
            "ml-distant",
            training_pool(),
            registry(),
            model="forest",  # type: ignore[arg-type]
        )


def test_ml_labelled_trains_on_the_labelled_pairs() -> None:
    """The labelled approach builds and names itself after its classifier."""
    matcher = build_matcher(
        "ml-labelled", training_pool(), registry(), labelled_pairs=labelled_pairs()
    )
    assert matcher.name == "ml-labelled-logreg"


def test_load_data_dir_reads_the_required_files_and_optional_pairs(
    tmp_path: Path,
) -> None:
    """``labelled_pairs`` appears only when the file exists."""
    write_data_dir(tmp_path)
    assert sorted(load_data_dir(tmp_path)) == [
        "answer_key",
        "npi_registry",
        "source_records",
    ]
    labelled_pairs().to_csv(tmp_path / "labelled_pairs.csv", index=False)
    assert "labelled_pairs" in load_data_dir(tmp_path)


def test_load_data_dir_names_the_missing_file(tmp_path: Path) -> None:
    """A folder without the required CSVs fails on the first one it cannot find."""
    with pytest.raises(FileNotFoundError, match="source_records"):
        load_data_dir(tmp_path)


def test_read_csv_keeps_leading_zeros_and_empty_cells(tmp_path: Path) -> None:
    """Everything is text: a ZIP keeps its leading zero and a blank stays blank."""
    path = tmp_path / "x.csv"
    path.write_text("zip,npi\n01234,\n", encoding="utf-8")
    frame = read_csv(path)
    assert frame["zip"].tolist() == ["01234"]
    assert frame["npi"].tolist() == [""]


def test_labelled_pairs_become_training_pairs_with_binary_labels() -> None:
    """``match`` is 1 and anything else is 0, in file order."""
    pairs, labels = pairs_from_labelled(labelled_pairs(), training_pool())
    assert labels == [1, 1, 0, 0]
    assert len(pairs) == 4
    assert pairs[2][0]["record_id"] == "p0"
    assert pairs[2][1]["record_id"] == "p2"


def test_the_learned_scorer_rejects_mismatched_training_data() -> None:
    """Pairs and labels must line up."""
    pairs = [(prepare(record())[0], prepare(record())[0])]
    with pytest.raises(ValueError, match="same length"):
        LearnedScorer("logreg").fit(pairs, [1, 0])


def test_a_pair_feature_vector_has_a_fixed_length() -> None:
    """Every pair, similar or not, yields the same number of features."""
    a = prepare(record())[0]
    b = prepare(record(last_name="Zed", phone="", zip=""))[0]
    assert len(pair_features(a, a)) == len(pair_features(a, b))


def test_the_pool_matcher_still_finds_a_provider_via_its_pool_record() -> None:
    """A record that matches a valid-NPI pool record gets that NPI from ``pool``."""
    pool = record(record_id="p1", npi=VALID_NPI)
    row = build_matcher("pool", pool, registry()).predict(record()).iloc[0]
    assert row["predicted_npi"] == VALID_NPI


MOVED_VALUES = {"address": "900 Pine Rd", "zip": "99999", "phone": "(999) 555-0000"}


def _probe_records() -> pd.DataFrame:
    """
    Records that tell the plain scorer from the improved one.

    A match, a moved provider (explained change), a Jr, and an unknown surname.
    """
    rows = [
        record_fields(record_id="a"),
        record_fields(record_id="b", **MOVED_VALUES),
        record_fields(record_id="c", suffix="Jr"),
        record_fields(record_id="d", last_name="Nobody"),
    ]
    return pd.DataFrame(rows)


def test_ensemble_plus_exposes_its_parts() -> None:
    """The factory returns the registry matcher, the pool matcher and their ensemble."""
    parts = ensemble_plus(registry(), training_pool())
    assert parts.registry.name == "registry"
    assert parts.pool.name == "pool"
    assert parts.ensemble.name == "ensemble-plus"
    assert parts.ensemble.matchers == [parts.registry, parts.pool]


def test_ensemble_plus_uses_the_improved_scorer() -> None:
    """A moved provider is explained, which the plain ensemble does not do."""
    plus = ensemble_plus(registry(), training_pool()).ensemble.predict(_probe_records())
    plain = build_matcher("ensemble", training_pool(), registry()).predict(
        _probe_records()
    )
    moved_plus = plus[plus["record_id"] == "b"].iloc[0]["score"]
    moved_plain = plain[plain["record_id"] == "b"].iloc[0]["score"]
    assert moved_plus > moved_plain


def test_every_user_of_the_recipe_agrees_with_the_factory() -> None:
    """``build_matcher`` and the guarded features give the factory's predictions."""
    expected = ensemble_plus(registry(), training_pool()).ensemble.predict(
        _probe_records()
    )
    by_name = build_matcher("ensemble-plus", training_pool(), registry())
    pd.testing.assert_frame_equal(by_name.predict(_probe_records()), expected)
    signals = Signals(registry(), training_pool())
    pd.testing.assert_frame_equal(signals.ensemble.predict(_probe_records()), expected)
    llm = build_matcher(
        "ensemble-llm",
        training_pool(),
        registry(),
        client=StubClient(choice="none"),
    )
    base = llm.predict(_probe_records())
    # With a model that always answers "none", only the borderline records can change
    # and they become abstentions; every accepted record keeps its base prediction.
    accepted = expected[
        (expected["score"] >= THRESHOLD) & (expected["margin"] >= MIN_MARGIN)
    ]
    kept = base[base["record_id"].isin(accepted["record_id"])]
    assert kept["predicted_npi"].tolist() == accepted["predicted_npi"].tolist()
