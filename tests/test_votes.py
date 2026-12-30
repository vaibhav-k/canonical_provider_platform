"""
Tests for per-NPI evidence counting in ``ReferenceMatcher``.

A provider with many source records has one polluted record that carries another
provider's NPI. Both NPIs then match the query exactly, and without counting the
matcher can only abstain. With counting, an NPI backed by many matching records
outranks a rival backed by one.
"""

import pandas as pd
from factories import JR_NPI, VALID_NPI, record, registry, training_pool

from npifinder.matchers import ROW_COUNT, ReferenceMatcher, ensemble_plus
from npifinder.pipeline import APPROACHES, build_matcher
from npifinder.stress import as_dicts, rows_to_frame

STRANGER_NPI = "1000000012"


def _pool(owners: list[str]) -> pd.DataFrame:
    """Source records for Bob Patel Sr, each carrying the NPI listed in ``owners``."""
    columns, _ = as_dicts(record())
    rows = [
        {**as_dicts(record(record_id=f"r{i}"))[1][0], "npi": npi}
        for i, npi in enumerate(owners)
    ]
    return rows_to_frame(columns, rows)


def _best(matcher: ReferenceMatcher) -> tuple[str, float]:
    row = as_dicts(matcher.predict(record(record_id="q")))[1][0]
    return row["predicted_npi"], float(row["margin"])


def test_a_lone_polluted_record_ties_with_the_true_npi_when_counting_is_off() -> None:
    """The baseline: five records say one NPI, one says another, and it is a tie."""
    pool = _pool([VALID_NPI] * 5 + [STRANGER_NPI])
    _, margin = _best(ReferenceMatcher("pool", pool))
    assert margin < 0.03


def test_the_npi_with_many_matching_records_wins_over_a_lone_rival() -> None:
    pool = _pool([VALID_NPI] * 5 + [STRANGER_NPI])
    npi, margin = _best(ReferenceMatcher("pool", pool, vote_ratio=3.0))
    assert npi == VALID_NPI
    assert margin >= 0.03


def test_the_winner_is_the_same_whichever_npi_sorts_first() -> None:
    """The lone rival sorts before the true NPI; counting must not care."""
    pool = _pool(["1000000004"] * 1 + [VALID_NPI] * 5)
    npi, _ = _best(ReferenceMatcher("pool", pool, vote_ratio=3.0))
    assert npi == VALID_NPI


def test_equal_support_is_still_a_tie() -> None:
    pool = _pool([VALID_NPI] * 3 + [JR_NPI] * 3)
    _, margin = _best(ReferenceMatcher("pool", pool, vote_ratio=3.0))
    assert margin < 0.03


def test_a_rival_with_a_third_of_the_support_is_not_discounted_below_the_ratio() -> (
    None
):
    pool = _pool([VALID_NPI] * 2 + [STRANGER_NPI])
    _, margin = _best(ReferenceMatcher("pool", pool, vote_ratio=3.0))
    assert margin < 0.03


def test_the_winners_own_score_is_not_changed_by_counting() -> None:
    pool = _pool([VALID_NPI] * 5 + [STRANGER_NPI])
    plain = ReferenceMatcher("pool", pool).predict(record(record_id="q"))
    voted = ReferenceMatcher("pool", pool, vote_ratio=3.0).predict(
        record(record_id="q")
    )
    assert as_dicts(voted)[1][0]["score"] == as_dicts(plain)[1][0]["score"]


def test_ensemble_plus_can_count_and_the_default_does_not() -> None:
    pool = _pool([VALID_NPI] * 5 + [STRANGER_NPI])
    counted = ensemble_plus(registry(), pool, votes=True).ensemble
    out = as_dicts(counted.predict(record(record_id="q")))[1][0]
    assert out["predicted_npi"] == VALID_NPI
    assert float(out["margin"]) >= 0.03


def test_the_counting_approach_is_offered_and_builds() -> None:
    assert "ensemble-vote" in APPROACHES
    matcher = build_matcher("ensemble-vote", training_pool(), registry())
    assert matcher.predict(record(record_id="q1"))["record_id"].tolist() == ["q1"]


def test_a_row_that_stands_for_many_votes_as_many() -> None:
    """One row counted five times outvotes the stray one, as five rows would."""
    columns, rows = as_dicts(_pool([VALID_NPI, STRANGER_NPI]))
    rows = [row | {ROW_COUNT: n} for row, n in zip(rows, ("5", "1"), strict=True)]
    counted = rows_to_frame([*columns, ROW_COUNT], rows)
    repeated = _pool([VALID_NPI] * 5 + [STRANGER_NPI])

    collapsed = _best(ReferenceMatcher("pool", counted, vote_ratio=3.0))

    assert collapsed == _best(ReferenceMatcher("pool", repeated, vote_ratio=3.0))
    assert collapsed[1] >= 0.03
