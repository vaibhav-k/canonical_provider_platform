"""
Real-world cases the first generator left out: how they are made and how they match.

Each case is something source systems do to a provider's record that the plain
name, address and phone noise did not cover: names in the wrong field or order,
accents, a broader specialty label, a blank city, and an NPI that has been retired.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from factories import record_fields

from npifinder.evaluate import decide, flag_deactivated, metrics
from npifinder.matchers import BlockIndex
from npifinder.normalize import prepare
from npifinder.pipeline import read_csv
from npifinder.scoring import pair_score, pair_score_plus, specialty_similarity
from npifinder.stress import as_dicts
from npifinder.synth import NoiseLevels, SynthError, synthesize

SAMPLE = Path(__file__).parent / "fixtures" / "nppes_registry_sample.csv"


def row(**overrides: str) -> dict[str, str]:
    """One normalised record for Bob Patel Sr, with ``overrides`` applied."""
    return prepare(pd.DataFrame([record_fields(**overrides)]))[0]


# ------------------------------------------------------------------ normalisation


def test_a_combined_last_comma_first_name_is_split() -> None:
    combined = row(first_name="", last_name="Patel, Robert")
    assert combined["last"] == "patel"
    assert combined["first"] == "robert"


def test_a_comma_in_a_surname_is_left_alone_when_a_first_name_is_given() -> None:
    assert row(first_name="Bob", last_name="Patel, Jr")["last"] == "pateljr"


def test_accents_do_not_change_a_match() -> None:
    plain = row(first_name="Jose", last_name="Garcia")
    accented = row(first_name="José", last_name="García")
    assert pair_score(plain, accented) == pytest.approx(pair_score(plain, plain))


# ------------------------------------------------------------------ scoring


def test_swapped_first_and_last_names_still_match() -> None:
    straight = row(first_name="Robert", last_name="Patel")
    swapped = row(first_name="Patel", last_name="Robert")
    assert pair_score(straight, swapped) >= 0.9
    assert pair_score_plus(straight, swapped) >= 0.9


def test_swapping_does_not_make_two_different_people_alike() -> None:
    a = row(first_name="Robert", last_name="Patel", phone="", address="1 A St")
    b = row(first_name="Maria", last_name="Lopez", phone="", address="9 B St")
    assert pair_score(a, b) < 0.6


def test_swapped_names_are_found_by_blocking() -> None:
    reference = [row(first_name="Robert", last_name="Patel", zip="", phone="")]
    swapped = row(first_name="Patel", last_name="Robert", zip="", phone="")
    assert BlockIndex(reference).candidates(swapped) == [0]


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ("Internal Medicine, Cardiovascular Disease", "Internal Medicine", 0.8),
        ("Internal Medicine", "Internal Medicine, Cardiovascular Disease", 0.8),
        ("Cardiology", "cardiology", 1.0),
        ("Dermatology", "Internal Medicine", 0.0),
        ("Dermatology", "", None),
    ],
)
def test_specialty_agreement_accepts_a_broader_label(
    a: str, b: str, expected: float | None
) -> None:
    assert specialty_similarity(row(specialty=a), row(specialty=b)) == expected


def test_a_broader_specialty_label_does_not_veto_a_good_match() -> None:
    full = row(specialty="Internal Medicine, Cardiovascular Disease")
    broad = row(specialty="Internal Medicine")
    other = row(specialty="Dermatology")
    assert pair_score_plus(full, broad) > pair_score_plus(full, other)
    assert pair_score_plus(full, broad) >= 0.95


# ------------------------------------------------------------------ generator

ALWAYS = {"A": 1.0, "B": 1.0, "C": 1.0}


def messy(**changes: object) -> NoiseLevels:
    """Noise that applies one new kind of mess to every record."""
    return NoiseLevels(**changes)  # type: ignore[arg-type]


def records_for(noise: NoiseLevels) -> pd.DataFrame:
    """Source records built from the real slice, with ``noise``."""
    data = synthesize(
        read_csv(SAMPLE), seed=2, hidden=10, no_npi=10, pairs=20, noise=noise
    )
    return data.source_records


def test_default_noise_includes_the_new_kinds_of_mess() -> None:
    noise = NoiseLevels()
    for name in (
        "name_swap",
        "name_combined",
        "accent",
        "broad_specialty",
        "blank_city",
    ):
        shares = getattr(noise, f"{name}_share")
        assert shares["A"] == 0.0
        assert shares["C"] > 0.0


def test_names_can_be_swapped() -> None:
    registry = read_csv(SAMPLE)
    swapped = records_for(messy(name_swap_share=ALWAYS))
    firsts = set(registry["first_name"].str.lower())
    lasts = set(registry["last_name"].str.lower())
    written = as_dicts(swapped)[1]
    bad = [
        r
        for r in written
        if str(r["last_name"]).lower() in firsts
        and str(r["first_name"]).lower() in lasts
    ]
    assert len(bad) > len(written) // 2


def test_names_can_be_combined_in_one_field() -> None:
    combined = records_for(messy(name_combined_share=ALWAYS))
    assert combined["last_name"].str.contains(", ").all()
    assert (combined["first_name"] == "").all()


def test_names_can_gain_accents() -> None:
    accented = records_for(messy(accent_share=ALWAYS))
    text = "".join(accented["first_name"]) + "".join(accented["last_name"])
    assert any(ord(c) > 127 for c in text)


def test_specialty_can_be_the_broader_label() -> None:
    registry = read_csv(SAMPLE)
    broad = records_for(messy(broad_specialty_share=ALWAYS))
    labels = set(broad["specialty"]) - {""}
    assert any("," in s for s in registry["specialty"])
    assert not any("," in s for s in labels)


def test_city_can_be_blank() -> None:
    assert (records_for(messy(blank_city_share=ALWAYS))["city"] == "").all()


def test_a_share_outside_zero_to_one_is_refused() -> None:
    with pytest.raises(SynthError, match="accent_share"):
        NoiseLevels(accent_share={"A": 0.0, "B": 2.0, "C": 0.0})
    with pytest.raises(SynthError, match="tiers"):
        NoiseLevels(blank_city_share={"A": 0.0})


def test_a_hyphenated_surname_can_lose_its_second_part() -> None:
    rows = as_dicts(read_csv(SAMPLE))[1][:60]
    registry = pd.DataFrame([{**r, "last_name": "Smith-Jones"} for r in rows])
    data = synthesize(
        registry,
        seed=1,
        hidden=5,
        no_npi=5,
        pairs=10,
        noise=messy(hyphen_drop_share=1.0),
    )
    names = set(data.source_records["last_name"])
    assert "Smith" in names
    assert "Smith-Jones" in names  # tier A keeps it whole


# ------------------------------------------------------------------ deactivated NPIs


def predictions(npi: str) -> pd.DataFrame:
    """One record the matcher answered with ``npi``."""
    return pd.DataFrame(
        {
            "record_id": ["r1"],
            "predicted_npi": [npi],
            "score": [0.99],
            "margin": [0.5],
        }
    )


def registry_with(status: str) -> pd.DataFrame:
    """A one-provider registry whose provider has ``status``."""
    return pd.DataFrame({"npi": ["1111111112"], "status": [status]})


def test_an_answer_pointing_at_a_deactivated_npi_is_flagged() -> None:
    decided = decide(predictions("1111111112"), 0.85, 0.03)
    flagged = flag_deactivated(decided, registry_with("deactivated"))
    assert flagged["npi_deactivated"].tolist() == [True]


def test_an_active_or_unanswered_record_is_not_flagged() -> None:
    active = flag_deactivated(
        decide(predictions("1111111112"), 0.85, 0.03), registry_with("active")
    )
    assert active["npi_deactivated"].tolist() == [False]
    unanswered = flag_deactivated(
        decide(predictions("1111111112"), 0.999, 0.03), registry_with("deactivated")
    )
    assert unanswered["npi_deactivated"].tolist() == [False]


def test_a_registry_without_status_flags_nothing() -> None:
    plain = pd.DataFrame({"npi": ["1111111112"]})
    flagged = flag_deactivated(decide(predictions("1111111112"), 0.85, 0.03), plain)
    assert not flagged["npi_deactivated"].any()


def test_metrics_count_the_answers_that_need_review() -> None:
    decided = decide(predictions("1111111112"), 0.85, 0.03)
    flagged = flag_deactivated(decided, registry_with("deactivated"))
    key = pd.DataFrame({"record_id": ["r1"], "true_npi": ["1111111112"]})
    assert metrics(flagged, key)["deactivated"].tolist() == [1]
    assert "deactivated" not in metrics(decided, key).columns


# ------------------------------------------------- learned and abstain features


def test_the_learned_features_see_swapped_names_as_the_same_person() -> None:
    from npifinder.learned import pair_features

    straight = row(first_name="Robert", last_name="Patel")
    swapped = row(first_name="Patel", last_name="Robert")
    assert pair_features(straight, swapped) == pair_features(straight, straight)


def test_the_abstainevidence_counts_swapped_names_as_agreeing() -> None:
    from npifinder.abstain import evidence

    straight = row(first_name="Robert", last_name="Patel")
    swapped = row(first_name="Patel", last_name="Robert")
    assert evidence(swapped, straight) == evidence(straight, straight)
