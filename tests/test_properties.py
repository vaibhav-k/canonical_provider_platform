# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
"""
Property tests: statements that must hold for every input, not just chosen ones.

Each test names the property in its docstring. They search with ``hypothesis`` and
shrink any failure to the smallest example, so a failure here is usually a real edge
case the example-based tests did not think of.
"""

from __future__ import annotations

import math

import pandas as pd
from factories import JR_NPI, VALID_NPI
from hypothesis import given
from hypothesis import strategies as st

from npifinder.evaluate import decide, wilson_interval
from npifinder.matchers import PREDICTION_COLUMNS
from npifinder.normalize import (
    canonical_first,
    norm_name,
    norm_phone,
    norm_street,
    norm_zip,
    prepare,
)
from npifinder.npi import is_valid_npi
from npifinder.scoring import pair_score, pair_score_plus

# ---- NPI check digit -----------------------------------------------------------------


def reference_check_digit(first_nine: str) -> str:
    """Luhn check digit of ``80840`` + the first nine digits, written independently."""
    total = 0
    for position, char in enumerate(reversed("80840" + first_nine)):
        digit = int(char) * (2 if position % 2 == 0 else 1)
        total += digit - 9 if digit > 9 else digit
    return str((10 - total % 10) % 10)


def _join(lead: str, rest: str) -> str:
    """Nine digits: a leading 1 or 2, then eight more."""
    return lead + rest


first_nine = st.builds(
    _join,
    st.sampled_from("12"),
    st.text(alphabet="0123456789", min_size=8, max_size=8),
)


@given(first_nine)
def test_an_npi_with_the_right_check_digit_is_valid(nine: str) -> None:
    """Nine digits starting 1 or 2, plus their Luhn digit, always validate."""
    assert is_valid_npi(nine + reference_check_digit(nine))


@given(first_nine, st.integers(min_value=1, max_value=9))
def test_changing_the_check_digit_invalidates_an_npi(nine: str, shift: int) -> None:
    """Any other final digit is rejected."""
    wrong = (int(reference_check_digit(nine)) + shift) % 10
    assert not is_valid_npi(nine + str(wrong))


@given(st.text(max_size=14))
def test_is_valid_npi_agrees_with_an_independent_implementation(text: str) -> None:
    """On arbitrary text, validity is exactly 'ten digits, 1 or 2 first, Luhn ok'."""
    stripped = text.strip()
    expected = (
        len(stripped) == 10
        and stripped.isascii()
        and stripped.isdigit()
        and stripped[0] in "12"
        and reference_check_digit(stripped[:9]) == stripped[9]
    )
    assert is_valid_npi(text) == expected


# ---- normalisation -------------------------------------------------------------------


@given(st.text())
def test_name_and_street_normalisation_is_idempotent(text: str) -> None:
    """Normalising twice gives the same answer as normalising once."""
    assert norm_name(norm_name(text)) == norm_name(text)
    assert norm_street(norm_street(text)) == norm_street(text)
    assert canonical_first(canonical_first(text)) == canonical_first(text)


# Text full of digits and the punctuation people put in phones and ZIP codes.
phone_like = st.text(alphabet="0123456789 -()+.x", max_size=24)


@given(st.one_of(st.text(), phone_like))
def test_phone_and_zip_are_digits_of_a_fixed_length_or_empty(text: str) -> None:
    """A phone is ten digits and a ZIP five digits, or empty; never anything else."""
    phone, zip_code = norm_phone(text), norm_zip(text)
    assert phone == "" or (len(phone) == 10 and phone.isdigit())
    assert zip_code == "" or (len(zip_code) == 5 and zip_code.isdigit())


@given(st.lists(st.text(max_size=12), max_size=6))
def test_prepare_keeps_every_record_in_order(ids: list[str]) -> None:
    """One normalised row per input row, in the same order."""
    frame = pd.DataFrame({"record_id": ids, "last_name": ids})
    assert [row["record_id"] for row in prepare(frame)] == ids


# ---- scoring -------------------------------------------------------------------------

word = st.text(alphabet="abcdefghijklmnopqrstuvwxyz ", max_size=10)
digits = st.text(alphabet="0123456789-() ", max_size=14)
records = st.fixed_dictionaries(
    {
        "record_id": st.just("r"),
        "npi": st.just(""),
        "first_name": word,
        "middle_name": word,
        "last_name": word,
        "suffix": st.sampled_from(["", "Sr", "Jr", "II"]),
        "specialty": st.sampled_from(["", "Cardiology", "Pediatrics"]),
        "address": st.text(alphabet="abc 0123456789", max_size=16),
        "zip": digits,
        "phone": digits,
        "state": st.sampled_from(["", "TX", "CA"]),
    }
)


def _perturb(
    base: dict[str, str], other: dict[str, str], fields: list[str]
) -> dict[str, str]:
    """``base`` with the listed fields taken from ``other``."""
    return {**base, **{f: other[f] for f in fields}}


MOVED_FIELDS = ["address", "zip", "phone"]
RENAMED_FIELDS = ["last_name"]


# The same provider after a move or a name change, which exercises the explained-change
# rule that two unrelated random records almost never reach.
def _related(
    base: dict[str, str], other: dict[str, str], fields: list[str]
) -> tuple[dict[str, str], dict[str, str]]:
    """``base`` and a copy of it with the listed fields taken from ``other``."""
    return base, _perturb(base, other, fields)


related_pairs = st.builds(
    _related,
    records,
    records,
    st.sampled_from([MOVED_FIELDS, RENAMED_FIELDS, MOVED_FIELDS + RENAMED_FIELDS, []]),
)


def _row(data: dict[str, str]) -> dict[str, str]:
    """Normalise one record dictionary."""
    return prepare(pd.DataFrame([data]))[0]


@given(records, records)
def test_scores_stay_between_zero_and_one(a: dict[str, str], b: dict[str, str]) -> None:
    """Both scorers return a similarity from 0 to 1 for any two records."""
    left, right = _row(a), _row(b)
    assert 0.0 <= pair_score(left, right) <= 1.0
    assert 0.0 <= pair_score_plus(left, right) <= 1.0


@given(records, records)
def test_scores_do_not_depend_on_which_record_comes_first(
    a: dict[str, str], b: dict[str, str]
) -> None:
    """Swapping the two records leaves both scores unchanged."""
    left, right = _row(a), _row(b)
    assert math.isclose(pair_score(left, right), pair_score(right, left))
    assert math.isclose(pair_score_plus(left, right), pair_score_plus(right, left))


@given(st.one_of(st.tuples(records, records), related_pairs))
def test_the_improved_scorer_never_lowers_a_score_except_by_veto(
    pair: tuple[dict[str, str], dict[str, str]],
) -> None:
    """``pair_score_plus`` is at least ``pair_score``, or 0 on a hard conflict."""
    left, right = _row(pair[0]), _row(pair[1])
    plus = pair_score_plus(left, right)
    assert plus >= pair_score(left, right) or plus == 0.0


# ---- decisions and intervals ---------------------------------------------------------

predictions = st.lists(
    st.tuples(
        st.sampled_from(["", VALID_NPI, JR_NPI]),
        st.floats(min_value=0.0, max_value=1.0),
        st.floats(min_value=0.0, max_value=1.0),
    ),
    max_size=12,
)


def _frame(rows: list[tuple[str, float, float]]) -> pd.DataFrame:
    """Predictions in the shape ``decide`` expects."""
    return pd.DataFrame(
        [(f"r{i}", n, s, m, "x") for i, (n, s, m) in enumerate(rows)],
        columns=PREDICTION_COLUMNS,
    )


@given(predictions, st.floats(0.0, 1.0), st.floats(0.0, 1.0), st.floats(0.0, 1.0))
def test_a_stricter_bar_never_accepts_more(
    rows: list[tuple[str, float, float]], t1: float, t2: float, margin: float
) -> None:
    """Raising the threshold can only remove answers, never add them."""
    low, high = sorted((t1, t2))
    frame = _frame(rows)
    answered_low = set(
        frame.loc[decide(frame, low, margin)["decided_npi"] != "", "record_id"]
    )
    answered_high = set(
        frame.loc[decide(frame, high, margin)["decided_npi"] != "", "record_id"]
    )
    assert answered_high <= answered_low


@given(st.floats(0.0, 1.0), st.floats(0.0, 1.0))
def test_a_prediction_exactly_at_the_bar_is_kept(score: float, margin: float) -> None:
    """The bar is inclusive: score == threshold and margin == min_margin is accepted."""
    frame = _frame([(VALID_NPI, score, margin)])
    assert decide(frame, score, margin)["decided_npi"].tolist() == [VALID_NPI]


@given(predictions, st.floats(0.0, 1.0), st.floats(0.0, 1.0))
def test_a_decision_is_the_prediction_or_nothing(
    rows: list[tuple[str, float, float]], threshold: float, margin: float
) -> None:
    """``decided_npi`` is either the predicted NPI or empty, and never invented."""
    decided = decide(_frame(rows), threshold, margin)
    for predicted, kept in zip(
        decided["predicted_npi"], decided["decided_npi"], strict=True
    ):
        assert kept in ("", predicted)


@given(st.integers(0, 500), st.integers(0, 500))
def test_the_wilson_interval_contains_the_observed_rate(a: int, b: int) -> None:
    """The interval lies in [0, 1] and contains successes / n."""
    successes, n = min(a, b), max(a, b)
    low, high = wilson_interval(successes, n)
    assert 0.0 <= low <= high <= 1.0
    if n:
        assert low - 1e-12 <= successes / n <= high + 1e-12
