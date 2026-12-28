"""Tests for the nickname and street-type tables in ``normalize``."""

from __future__ import annotations

import pandas as pd
import pytest

from npifinder.normalize import (
    NICKNAMES,
    STREET_ABBREVIATIONS,
    canonical_first,
    norm_name,
    norm_phone,
    norm_street,
    norm_suffix,
    prepare,
    street_number,
)
from npifinder.scoring import first_similarity


def _first(name: str) -> dict[str, str]:
    """The normalised row of a record that has only a first name."""
    return prepare(pd.DataFrame({"first_name": [name]}))[0]


# --- the tables themselves ---------------------------------------------------------


def test_every_nickname_is_a_lower_case_word_of_letters() -> None:
    """Keys are looked up after ``norm_name``, so any other key could never match."""
    for nickname, formal in NICKNAMES.items():
        assert nickname.isalpha()
        assert nickname == nickname.lower()
        assert formal.isalpha()
        assert formal == formal.lower()


def test_no_formal_name_is_itself_a_nickname() -> None:
    """A nickname maps to its final form in one step; mapping twice changes nothing."""
    assert not set(NICKNAMES.values()) & set(NICKNAMES)


def test_a_nickname_never_maps_to_itself() -> None:
    assert all(nickname != formal for nickname, formal in NICKNAMES.items())


def test_every_street_type_is_lower_case_letters() -> None:
    """Tokens are lower-cased and stripped of punctuation before the lookup."""
    for long, short in STREET_ABBREVIATIONS.items():
        assert long.isalpha()
        assert long == long.lower()
        assert short.isalpha()
        assert short == short.lower()


def test_normalising_a_street_line_twice_changes_nothing() -> None:
    """A short form is never expanded again, so the result is stable."""
    for long in STREET_ABBREVIATIONS:
        once = norm_street(f"12 Oak {long}")
        assert norm_street(once) == once


# --- known mappings ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("written", "canonical"),
    [
        ("Bob", "robert"),
        ("Robbie", "robert"),
        ("Billy", "william"),
        ("Liam", "william"),
        ("Betty", "elizabeth"),
        ("Katie", "katherine"),
        ("Trish", "patricia"),
        ("Danny", "daniel"),
        ("Em", "emily"),
        ("Chuck", "charles"),
        ("Zach", "zachary"),
        ("Zack", "zachary"),
        ("Priya", "priya"),  # not a nickname: kept, normalised
    ],
)
def test_nicknames_map_to_the_formal_name(written: str, canonical: str) -> None:
    assert canonical_first(written) == canonical


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        ("12 Oak Street", "12 oak st"),
        ("12 OAK ST.", "12 oak st"),
        ("9 Maple Lane", "9 maple ln"),
        ("9 Maple Ln", "9 maple ln"),
        ("4 Harbor Court", "4 harbor ct"),
        ("700 Route 9", "700 rte 9"),
        ("33 Mill Bypass", "33 mill byp"),
        ("5 Lake Center", "5 lake ctr"),
        ("5 Lake Centre", "5 lake ctr"),
        ("8 Elm Way", "8 elm way"),
    ],
)
def test_street_types_use_one_short_form(written: str, expected: str) -> None:
    assert norm_street(written) == expected


# --- what the abbreviation of every token means for matching ------------------------


def test_a_street_name_that_is_also_a_street_type_still_matches_itself() -> None:
    """``Hill`` in "8520 HILL DRIVE" is shortened on both sides, so they agree."""
    assert norm_street("8520 HILL DRIVE") == norm_street("8520 Hill Dr")
    assert norm_street("8520 HILL DRIVE") == "8520 hl dr"


def test_a_spelled_out_and_an_abbreviated_street_type_agree() -> None:
    assert norm_street("100 Ridge Road") == norm_street("100 RIDGE RD.")


# --- the names the mapping cannot join ---------------------------------------------
# These pin today's behaviour so a change to the table is a visible, deliberate choice.


@pytest.mark.parametrize(
    ("short", "formal"),
    [("Al", "Alexander"), ("Max", "Maxwell"), ("Phil", "Phillip"), ("Ted", "Edward")],
)
def test_a_nickname_matches_the_formal_name_it_maps_to(short: str, formal: str) -> None:
    assert first_similarity(_first(short), _first(formal)) == 1.0


@pytest.mark.parametrize(
    ("short", "other"),
    [("Al", "Alan"), ("Max", "Maxine"), ("Phil", "Philip"), ("Ted", "Theodore")],
)
def test_a_nickname_does_not_match_a_different_formal_name_exactly(
    short: str, other: str
) -> None:
    """Close, but not equal: the first name cannot decide such a pair alone."""
    similarity = first_similarity(_first(short), _first(other))
    assert similarity is not None
    assert similarity < 1.0


# --- accents and missing values ----------------------------------------------------


@pytest.mark.parametrize(
    ("written", "expected"),
    [("José", "jose"), ("Müller", "muller"), ("Zoë O'Neil", "zoeoneil")],
)
def test_accented_letters_fold_to_plain_letters(written: str, expected: str) -> None:
    """A name must not lose a letter just because one source kept its accent."""
    assert norm_name(written) == expected


def test_an_accented_and_a_plain_spelling_agree_after_the_nickname_lookup() -> None:
    assert canonical_first("Josè") == canonical_first("Jose")


@pytest.mark.parametrize("missing", [None, float("nan"), pd.NA])
def test_every_kind_of_missing_value_is_an_empty_name(missing: object) -> None:
    """``pd.NA`` used to become the text ``"na"``."""
    assert norm_name(missing) == ""


# --- generational suffixes ---------------------------------------------------------


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        ("Jr", "jr"),
        ("Jr.", "jr"),
        ("Junior", "jr"),
        ("SENIOR", "sr"),
        ("Sr.", "sr"),
        ("II", "ii"),
        ("2nd", "ii"),
        ("Second", "ii"),
        ("III", "iii"),
        ("3rd", "iii"),
        ("IV", "iv"),
        ("4th", "iv"),
        ("", ""),
    ],
)
def test_suffixes_use_one_short_form(written: str, expected: str) -> None:
    assert norm_suffix(written) == expected


def test_a_missing_suffix_is_empty() -> None:
    assert norm_suffix(None) == ""


def test_prepare_uses_the_short_suffix_so_junior_agrees_with_jr() -> None:
    rows = prepare(pd.DataFrame({"suffix": ["Junior", "Jr."]}))
    assert rows[0]["suffix"] == rows[1]["suffix"] == "jr"


# --- directionals and punctuation in streets ---------------------------------------


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        ("100 North Oak Ave.", "100 n oak ave"),
        ("100 N Oak Avenue", "100 n oak ave"),
        ("12 West St", "12 w st"),
        ("12 W Street", "12 w st"),
        ("7 Pine Southeast", "7 pine se"),
        ("12 O'Connor Street", "12 oconnor st"),
    ],
)
def test_directionals_and_apostrophes_have_one_form(
    written: str, expected: str
) -> None:
    assert norm_street(written) == expected


def test_a_street_type_is_not_shortened_when_it_opens_the_line() -> None:
    """Only a token after the first can be a type; the first may be the street name."""
    assert norm_street("Parkway Plaza") == "parkway plz"
    assert norm_street("12 Parkway") == "12 pkwy"


# --- house numbers -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("street", "expected"),
    [
        ("12 oak st", "12"),
        ("12a oak st", "12"),
        ("1234 main st", "1234"),
        ("100", "100"),
        ("oak st", ""),
        ("", ""),
    ],
)
def test_the_house_number_is_the_leading_digits(street: str, expected: str) -> None:
    assert street_number(street) == expected


# --- phone numbers -----------------------------------------------------------------


@pytest.mark.parametrize(
    "written",
    [
        "(214) 555-0101",
        "214.555.0101",
        "1-214-555-0101",
        "+1 214 555 0101",
        "12145550101",
        "214-555-0101 x123",
        "214-555-0101x123",
        "214-555-0101 ext 12",
        "214-555-0101 ext. 12",
        "214-555-0101 Ext: 12",
        "(214) 555-0101 extension 9",
        "214-555-0101 #12",
        "2145550101 x",
    ],
)
def test_a_phone_number_is_its_ten_digits_whatever_surrounds_them(
    written: str,
) -> None:
    assert norm_phone(written) == "2145550101"


@pytest.mark.parametrize("written", ["555-0101", "+44 20 7946 0958", "", None])
def test_a_number_that_is_not_a_north_american_line_is_missing(
    written: str | None,
) -> None:
    """Better empty (skipped) than a guess that could read as a mismatch."""
    assert norm_phone(written) == ""


def test_emma_is_a_name_of_its_own() -> None:
    assert NICKNAMES.get("emma", "emma") == "emma"
    assert NICKNAMES["emmy"] == "emily"
