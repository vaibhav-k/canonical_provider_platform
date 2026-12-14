# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false
# These three checks are relaxed in this module only. Some pandas-stubs releases
# type DataFrame.copy/merge/groupby/where as Unknown, which is a stub limitation,
# not a flaw in this code; every other strict check still applies.
"""
Tests for the npifinder package.

The fixtures are tiny hand-made tables (a registry of three providers, including a Sr
and Jr at one address), so each test can state exactly what it expects. Accuracy on
realistic data is measured by the command line, not here.
"""

from pathlib import Path

import pandas as pd
import pytest

from npifinder.evaluate import decide, metrics
from npifinder.learned import (
    LearnedScorer,
    pair_features,
    pairs_from_labelled,
    pairs_from_valid_npis,
)
from npifinder.matchers import (
    PREDICTION_COLUMNS,
    EnsembleMatcher,
    pool_matcher,
    registry_matcher,
    registry_reference,
)
from npifinder.normalize import (
    canonical_first,
    norm_phone,
    norm_street,
    norm_zip,
    prepare,
)
from npifinder.npi import is_valid_npi
from npifinder.pipeline import build_matcher

VALID_NPI = "1234567893"  # standard NPI check-digit example


def registry() -> pd.DataFrame:
    """A three-provider registry; Robert Patel Sr and Jr share an address and phone."""
    return pd.DataFrame(
        [
            {
                "npi": VALID_NPI,
                "first_name": "Robert",
                "last_name": "Patel",
                "suffix": "Sr",
                "specialty": "Cardiology",
                "practice_address": "12 Oak Street",
                "city": "Dallas",
                "state": "TX",
                "zip": "75001",
                "phone": "214-555-0101",
            },
            {
                "npi": "1000000004",
                "first_name": "Robert",
                "last_name": "Patel",
                "suffix": "Jr",
                "specialty": "Cardiology",
                "practice_address": "12 Oak Street",
                "city": "Dallas",
                "state": "TX",
                "zip": "75001",
                "phone": "214-555-0101",
            },
            {
                "npi": "1000000012",
                "first_name": "Maria",
                "last_name": "Lopez",
                "suffix": "",
                "specialty": "Pediatrics",
                "practice_address": "9 Elm Avenue",
                "city": "Austin",
                "state": "TX",
                "zip": "78701",
                "phone": "512-555-0102",
            },
        ]
    )


def record(**overrides: str) -> pd.DataFrame:
    """One source record for Bob Patel Sr; keyword arguments replace its fields."""
    base = {
        "record_id": "r1",
        "npi": "",
        "first_name": "Bob",
        "last_name": "Patel",
        "suffix": "Sr",
        "specialty": "Cardiology",
        "address": "12 OAK ST",
        "city": "Dallas",
        "state": "TX",
        "zip": "75001-1234",
        "phone": "(214) 555-0101",
    }
    return pd.DataFrame([{**base, **overrides}])


def test_npi_check_digit() -> None:
    """A correct check digit passes; a wrong digit, short or empty value fails."""
    assert is_valid_npi(VALID_NPI)
    assert not is_valid_npi("1234567894")
    assert not is_valid_npi("123")
    assert not is_valid_npi("")


def test_normalisation() -> None:
    """Names, streets, phones and ZIPs reduce to one comparable form."""
    assert canonical_first("Bob") == "robert"
    assert norm_street("12 Oak Street") == norm_street("12 OAK ST.") == "12 oak st"
    assert norm_phone("(214) 555-0101") == "2145550101"
    assert norm_phone("555-0101") == ""
    assert norm_zip("75001-1234") == "75001"


def test_registry_matcher_uses_nickname_and_suffix() -> None:
    """Bob finds Robert, and the suffix picks Sr or Jr."""
    pred = registry_matcher(registry()).predict(record()).iloc[0]
    assert pred["predicted_npi"] == VALID_NPI  # Sr, not Jr
    pred_jr = registry_matcher(registry()).predict(record(suffix="Jr")).iloc[0]
    assert pred_jr["predicted_npi"] == "1000000004"


def test_unknown_provider_gets_low_score() -> None:
    """A provider not in the registry is not confidently matched to anyone."""
    pred = (
        registry_matcher(registry())
        .predict(
            record(
                first_name="Zed",
                last_name="Quimby",
                address="1 Nowhere Rd",
                phone="",
                zip="",
            )
        )
        .iloc[0]
    )
    assert pred["score"] < 0.85 or pred["predicted_npi"] == ""


def test_pool_matcher_ignores_invalid_npis() -> None:
    """Pool records with a malformed NPI are never copied from."""
    pool = pd.concat(
        [record(npi="1234567890"), record(record_id="r2", npi=VALID_NPI)],
        ignore_index=True,
    )
    pred = pool_matcher(pool).predict(record(record_id="q")).iloc[0]
    assert pred["predicted_npi"] == VALID_NPI


def test_ensemble_adds_agreement_bonus() -> None:
    """Two matchers proposing the same NPI raise the score by the agreement bonus."""
    reg = registry_matcher(registry())
    pool = pool_matcher(pd.concat([record(npi=VALID_NPI)], ignore_index=True))
    alone = reg.predict(record()).iloc[0]["score"]
    combined = EnsembleMatcher([reg, pool]).predict(record()).iloc[0]
    assert combined["predicted_npi"] == VALID_NPI
    assert combined["score"] == pytest.approx(min(1.0, alone + 0.05))


def test_decide_and_metrics() -> None:
    """Low scores abstain, and every rate is computed on the right base."""
    preds = pd.DataFrame(
        {
            "record_id": ["a", "b", "c"],
            "predicted_npi": ["1", "2", "3"],
            "score": [0.95, 0.9, 0.5],
            "margin": [0.5, 0.5, 0.5],
            "method": "x",
        }
    )
    key = pd.DataFrame(
        {
            "record_id": ["a", "b", "c"],
            "true_npi": ["1", "9", "3"],
            "quality_tier": ["A", "A", "C"],
        }
    )
    result = metrics(decide(preds, threshold=0.85, min_margin=0.03), key).iloc[0]
    assert result["coverage"] == pytest.approx(2 / 3)
    assert result["correct_rate"] == pytest.approx(1 / 3)
    assert result["wrong_rate"] == pytest.approx(1 / 3)
    assert result["precision"] == pytest.approx(0.5)
    by_tier = metrics(decide(preds, 0.85, 0.03), key, by="quality_tier")
    assert set(by_tier["group"]) == {"A", "C"}


def test_npi_must_start_with_1_or_2() -> None:
    """An NPI with a valid check digit but a leading 3 is rejected."""
    assert not is_valid_npi(
        "3000000000"
    )  # passes the check digit but has a bad first digit


def test_ensemble_score_is_capped_at_one() -> None:
    """Many agreeing matchers cannot push the score above 1."""
    reg = registry_matcher(registry())
    combined = EnsembleMatcher([reg, reg, reg]).predict(record()).iloc[0]
    assert combined["score"] <= 1.0


def test_duplicate_record_ids_are_rejected() -> None:
    """Repeated record ids raise a clear error instead of mixing up results."""
    dup = pd.concat([record(), record()], ignore_index=True)
    with pytest.raises(ValueError, match="unique"):
        registry_matcher(registry()).predict(dup)
    with pytest.raises(ValueError, match="unique"):
        EnsembleMatcher([registry_matcher(registry())]).predict(dup)


def test_metrics_rejects_records_missing_from_answer_key() -> None:
    """Records absent from the answer key raise rather than being dropped silently."""
    decided = pd.DataFrame({"record_id": ["a", "b"], "decided_npi": ["1", "2"]})
    key = pd.DataFrame({"record_id": ["a"], "true_npi": ["1"]})
    with pytest.raises(ValueError, match="answer key"):
        metrics(decided, key)


def test_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The command runs on small CSV files, prints results and saves predictions."""
    from npifinder.cli import main

    reg = registry()
    pool = record(record_id="p1", npi=VALID_NPI)
    test = record(record_id="t1")
    key = pd.DataFrame(
        {
            "record_id": ["t1"],
            "true_npi": [VALID_NPI],
            "quality_tier": ["A"],
            "case_type": ["standard"],
        }
    )
    for name, frame in {
        "source_records": pool,
        "npi_registry": reg,
        "answer_key": key,
        "hidden_npi_test": test,
        "no_npi_test": test,
    }.items():
        frame.to_csv(tmp_path / f"{name}.csv", index=False)

    main(
        [
            "--data-dir",
            str(tmp_path),
            "--approaches",
            "ensemble",
            "--slice",
            "quality_tier",
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    shown = capsys.readouterr().out
    assert "ensemble on hidden_npi" in shown
    saved = pd.read_csv(
        tmp_path / "out" / "ensemble_hidden_npi.csv", dtype=str, keep_default_na=False
    )
    assert saved["decided_npi"].tolist() == [VALID_NPI]


def training_pool() -> pd.DataFrame:
    """Source records that carry valid NPIs, for the distant-supervision builder."""
    rows: list[dict[str, str]] = []
    for i, (npi, first, last) in enumerate(
        [
            (VALID_NPI, "Robert", "Patel"),
            ("1000000004", "Robert", "Patel"),
            ("1000000012", "Maria", "Lopez"),
        ]
    ):
        rows.append(
            {
                "record_id": f"p{i}",
                "npi": npi,
                "first_name": first,
                "last_name": last,
                "suffix": "",
                "specialty": "Cardiology",
                "address": "12 Oak Street",
                "suite": "",
                "city": "Dallas",
                "state": "TX",
                "zip": "75001",
                "phone": "214-555-0101",
            }
        )
    return pd.DataFrame(rows)


def test_pair_features_has_similarity_and_missing_flag_per_field() -> None:
    """Each field gives a similarity and a missing flag; a blank phone is flagged."""
    a, b = prepare(record())[0], prepare(record(phone=""))[0]
    features = pair_features(a, b)
    assert len(features) % 2 == 0
    assert all(0.0 <= f <= 1.0 for f in features)
    assert sum(features[1::2]) >= 1  # the phone comparison is flagged as missing


def test_pairs_from_valid_npis_builds_matches_and_hard_negatives() -> None:
    """Same-NPI pairs are labelled 1 and different-NPI look-alikes are labelled 0."""
    pairs, labels = pairs_from_valid_npis(training_pool(), registry())
    assert len(pairs) == len(labels)
    assert set(labels) == {0, 1}
    for (a, b), label in zip(pairs, labels, strict=True):
        assert (a["npi"] == b["npi"]) == bool(label)


def test_pairs_from_labelled_rejects_unknown_ids() -> None:
    """A labelled pair that names a record not in the pool is an error."""
    labelled = pd.DataFrame(
        {"record_id_a": ["p0"], "record_id_b": ["nope"], "label": ["match"]}
    )
    with pytest.raises(ValueError, match="not in the pool"):
        pairs_from_labelled(labelled, training_pool())


def test_learned_scorer_needs_both_classes_and_known_model() -> None:
    """Training needs matches and non-matches, and an unknown model name is refused."""
    pairs, _ = pairs_from_valid_npis(training_pool(), registry())
    with pytest.raises(ValueError, match="both matches and non-matches"):
        LearnedScorer().fit(pairs, [1] * len(pairs))
    with pytest.raises(ValueError, match="Unknown model"):
        LearnedScorer("forest")  # type: ignore[arg-type]


def test_learned_scorer_prefers_the_true_match() -> None:
    """On a toy training set, the trained scorer ranks the same person above another."""
    ref = prepare(registry_reference(registry()))
    patel, _, lopez = ref
    # Toy training set: a row matches itself and never matches a different person.
    pairs = [(patel, patel), (lopez, lopez), (patel, lopez), (lopez, patel)] * 5
    labels = [1, 1, 0, 0] * 5
    scorer = LearnedScorer("logreg").fit(pairs, labels)
    query = prepare(record())[0]
    good, bad = scorer(query, [patel, lopez])
    assert good > bad


def test_ml_distant_approach_end_to_end() -> None:
    """The ml-distant approach trains, predicts, and reports the expected columns."""
    matcher = build_matcher("ml-distant", training_pool(), registry(), model="gbm")
    out = matcher.predict(record())
    assert list(out.columns) == list(PREDICTION_COLUMNS)
    assert out.loc[0, "predicted_npi"] in set(registry()["npi"])
    assert 0.0 <= float(out["score"].iloc[0]) <= 1.0
    assert out.loc[0, "method"] == "ml-distant-gbm"


def test_ensemble_margin_is_limited_by_a_matchers_own_tie() -> None:
    """If the backing matcher saw a tie, a second matcher's agreement cannot hide it."""

    class Fixed:
        name = "fixed"

        def __init__(self, npi: str, score: float, margin: float) -> None:
            self.row = (npi, score, margin)

        def predict(self, records: pd.DataFrame) -> pd.DataFrame:
            npi, score, margin = self.row
            return pd.DataFrame(
                [(records["record_id"].iloc[0], npi, score, margin, self.name)],
                columns=list(PREDICTION_COLUMNS),
            )

    ensemble = EnsembleMatcher([Fixed("A", 0.95, 0.0), Fixed("A", 0.96, 0.0)])
    out = ensemble.predict(record())
    assert out.loc[0, "predicted_npi"] == "A"
    assert out.loc[0, "margin"] == 0.0
    # One matcher that saw a close rival blocks the answer ...
    blocked = EnsembleMatcher([Fixed("A", 0.95, 0.0), Fixed("A", 0.96, 0.4)])
    assert blocked.predict(record()).loc[0, "margin"] == 0.0
    # ... unless the lenient rule is chosen.
    lenient = EnsembleMatcher(
        [Fixed("A", 0.95, 0.0), Fixed("A", 0.96, 0.4)], margin_rule="max"
    )
    assert lenient.predict(record()).loc[0, "margin"] == pytest.approx(0.4)


def test_prediction_does_not_depend_on_reference_row_order() -> None:
    """Exact ties are broken the same way whatever order the reference rows come in."""
    tied = pd.concat([registry().iloc[:2], registry().iloc[:2]]).reset_index(drop=True)
    tied.loc[2:, "npi"] = ["1000000004", VALID_NPI]  # same people, ids swapped
    a = registry_matcher(tied).predict(record())
    b = registry_matcher(tied.iloc[::-1].reset_index(drop=True)).predict(record())
    assert a.loc[0, "predicted_npi"] == b.loc[0, "predicted_npi"]


def test_ml_labelled_requires_labelled_pairs() -> None:
    """ml-labelled without labelled pairs says what is missing."""
    with pytest.raises(ValueError, match="labelled_pairs"):
        build_matcher("ml-labelled", training_pool(), registry())


def test_hard_conflicts_veto_a_match() -> None:
    """Different suffixes or middle initials score 0; a blank one is not a conflict."""
    from npifinder.scoring import has_hard_conflict, pair_score_plus

    sr, jr = prepare(record(suffix="Sr"))[0], prepare(record(suffix="Jr"))[0]
    assert has_hard_conflict(sr, jr)
    assert pair_score_plus(sr, jr) == 0.0
    no_suffix = prepare(record(suffix=""))[0]
    assert not has_hard_conflict(sr, no_suffix)
    mid_a = prepare(record(middle_name="A"))[0]
    mid_b = prepare(record(middle_name="B"))[0]
    assert pair_score_plus(mid_a, mid_b) == 0.0


def test_a_moved_provider_is_explained_but_capped() -> None:
    """A moved provider scores at the cap, unless the specialty also differs."""
    from npifinder.scoring import EXPLAINED_CHANGE_CAP, pair_score, pair_score_plus

    old = prepare(record())[0]
    moved = prepare(record(address="900 Pine Rd", zip="99999", phone="(999) 555-0000"))[
        0
    ]
    assert pair_score(old, moved) < 0.85
    assert pair_score_plus(old, moved) == pytest.approx(EXPLAINED_CHANGE_CAP)
    other_specialty = prepare(
        record(
            address="900 Pine Rd",
            zip="99999",
            phone="(999) 555-0000",
            specialty="Oncology",
        )
    )[0]
    assert (
        pair_score_plus(old, other_specialty) < 0.85
    )  # a different specialty is not explained


def test_a_name_change_is_explained_when_place_agrees() -> None:
    """A new surname is explained if the place agrees, but not if it changed too."""
    from npifinder.scoring import EXPLAINED_CHANGE_CAP, pair_score, pair_score_plus

    before = prepare(record())[0]
    after = prepare(record(last_name="Okafor"))[0]
    assert pair_score(before, after) < EXPLAINED_CHANGE_CAP
    assert pair_score_plus(before, after) == pytest.approx(EXPLAINED_CHANGE_CAP)
    both = prepare(
        record(last_name="Okafor", address="900 Pine Rd", phone="(999) 555-0000")
    )[0]
    assert (
        pair_score_plus(before, both) < 0.85
    )  # name and place both changed: no explanation
