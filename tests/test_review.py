"""The review workflow: the queue a person fills in, and what comes back from it."""

from __future__ import annotations

import pandas as pd
import pytest

from npifinder.audit import AuditRow
from npifinder.matchers import Candidates
from npifinder.review import (
    QUEUE_COLUMNS,
    ReviewError,
    apply_reviews,
    merge_labels,
    review_queue,
    spot_check_estimate,
)

REGISTRY = pd.DataFrame(
    {
        "npi": ["1234567893", "1245319599", "1043566623"],
        "first_name": ["Robert", "Ann", "Sam"],
        "last_name": ["Patel", "Lee", "Cho"],
        "specialty": ["Cardiology", "Dermatology", "Oncology"],
        "practice_address": ["1 Main St", "2 Oak Ave", "3 Elm Rd"],
        "city": ["Dallas", "Chicago", "Austin"],
        "state": ["TX", "IL", "TX"],
        "zip": ["75001", "60601", "73301"],
    }
)
RECORDS = pd.DataFrame(
    {
        "record_id": ["a", "b", "c", "d"],
        "first_name": ["Bob", "Ann", "S", "Zed"],
        "last_name": ["Patel", "Lee", "Cho", "Zed"],
        "address": ["1 Main", "2 Oak", "3 Elm", ""],
        "city": ["Dallas", "Chicago", "Austin", ""],
        "state": ["TX", "IL", "TX", ""],
        "zip": ["75001", "60601", "73301", ""],
        "phone": ["", "", "", ""],
        "specialty": ["Cardiology", "", "Oncology", ""],
    }
)


def audit(rid: str, predicted: str, outcome: str, reason: str) -> AuditRow:
    return {
        "run_id": "r1",
        "record_id": rid,
        "predicted_npi": predicted,
        "score": "0.9000",
        "margin": "0.2000",
        "outcome": outcome,
        "reason": reason,
        "final_npi": predicted if outcome == "accepted" else "",
    }


AUDIT = [
    audit("a", "1234567893", "accepted", "accepted"),
    audit("b", "1245319599", "review", "low_score"),
    audit("c", "1043566623", "accepted", "accepted"),
    audit("d", "", "review", "no_candidate"),
]
CANDIDATES: Candidates = {
    "a": [("1234567893", 0.97, {})],
    "b": [("1245319599", 0.7, {}), ("1043566623", 0.5, {})],
    "c": [("1043566623", 0.95, {})],
    "d": [],
}


def queue(spot: int = 0, seed: int = 0) -> list[dict[str, str]]:
    return review_queue(
        AUDIT, RECORDS, CANDIDATES, REGISTRY, spot_check=spot, seed=seed
    )


def test_the_queue_holds_every_record_a_person_must_look_at() -> None:
    rows = queue()
    assert [(r["record_id"], r["kind"], r["reason"]) for r in rows] == [
        ("b", "review", "low_score"),
        ("d", "review", "no_candidate"),
    ]
    assert set(rows[0]) == set(QUEUE_COLUMNS)


def test_a_queue_row_shows_the_record_and_its_candidates_in_plain_words() -> None:
    row = queue()[0]
    assert row["last_name"] == "Lee"
    assert row["cand1_npi"] == "1245319599"
    assert row["cand1_name"] == "Ann Lee"
    assert row["cand1_where"] == "2 Oak Ave, Chicago, IL 60601"
    assert row["cand1_score"] == "0.70"
    assert row["cand2_npi"] == "1043566623"
    assert row["cand3_npi"] == ""
    assert row["chosen_npi"] == row["reviewer"] == row["note"] == ""


def test_the_spot_check_adds_accepted_answers_for_a_person_to_confirm() -> None:
    rows = queue(spot=1)
    spot = [r for r in rows if r["kind"] == "spot_check"]
    assert len(spot) == 1
    assert spot[0]["record_id"] in {"a", "c"}
    assert (
        spot[0]["proposed_npi"]
        == AUDIT[0 if spot[0]["record_id"] == "a" else 2]["predicted_npi"]
    )


def test_the_spot_check_sample_is_repeatable() -> None:
    assert queue(spot=1, seed=3) == queue(spot=1, seed=3)  # NOSONAR


def test_a_spot_check_cannot_be_larger_than_the_accepted_answers() -> None:
    assert len([r for r in queue(spot=50) if r["kind"] == "spot_check"]) == 2


def filled(rows: list[dict[str, str]], **chosen: str) -> list[dict[str, str]]:
    out = [dict(r) for r in rows]
    for r in out:
        if r["record_id"] in chosen:
            r["chosen_npi"] = chosen[r["record_id"]]
            r["reviewer"] = "Dana"
    return out


def test_a_reviewed_record_takes_the_reviewers_npi() -> None:
    result = apply_reviews(AUDIT, filled(queue(), b="1245319599"), REGISTRY)
    by_id = {r["record_id"]: r for r in result}
    assert by_id["b"]["final_npi"] == "1245319599"
    assert by_id["b"]["source"] == "reviewer"
    assert by_id["b"]["reviewer"] == "Dana"
    assert by_id["a"]["source"] == "machine"
    assert by_id["a"]["final_npi"] == "1234567893"


def test_none_means_the_provider_is_not_in_the_registry() -> None:
    result = apply_reviews(AUDIT, filled(queue(), d="NONE"), REGISTRY)
    d = next(r for r in result if r["record_id"] == "d")
    assert (d["final_npi"], d["source"]) == ("", "reviewer")
    assert d["decision"] == "no_match"


def test_a_record_not_yet_reviewed_stays_pending_and_blank() -> None:
    result = apply_reviews(AUDIT, queue(), REGISTRY)
    b = next(r for r in result if r["record_id"] == "b")
    assert (b["final_npi"], b["source"], b["decision"]) == ("", "pending", "pending")


def test_a_reviewer_can_type_any_valid_npi_in_the_registry() -> None:
    result = apply_reviews(AUDIT, filled(queue(), b="1043566623"), REGISTRY)
    assert next(r for r in result if r["record_id"] == "b")["final_npi"] == "1043566623"


@pytest.mark.parametrize(
    ("value", "problem"),
    [
        ("1234567890", "not a valid NPI"),
        ("1992999999", "not in the registry"),
        ("abc", "not a valid NPI"),
    ],
)
def test_a_bad_npi_is_refused_with_the_record_and_reason(
    value: str, problem: str
) -> None:
    with pytest.raises(ReviewError, match=problem):
        apply_reviews(AUDIT, filled(queue(), b=value), REGISTRY)


def test_a_choice_without_a_reviewer_name_is_refused() -> None:
    rows = queue()
    rows[0]["chosen_npi"] = "1245319599"
    with pytest.raises(ReviewError, match="reviewer"):
        apply_reviews(AUDIT, rows, REGISTRY)


def test_a_record_that_was_not_in_the_queue_is_refused() -> None:
    rows = filled(queue(), b="1245319599")
    rows.append({**rows[0], "record_id": "zzz"})
    with pytest.raises(ReviewError, match="zzz"):
        apply_reviews(AUDIT, rows, REGISTRY)


def test_every_problem_is_listed_not_just_the_first() -> None:
    rows = filled(queue(), b="1234567890", d="abc")
    with pytest.raises(ReviewError) as caught:
        apply_reviews(AUDIT, rows, REGISTRY)
    assert "b" in str(caught.value)
    assert "d" in str(caught.value)


def test_a_spot_check_the_reviewer_disagrees_with_is_overridden() -> None:
    rows = queue(spot=2)
    chosen = {r["record_id"]: "1245319599" for r in rows if r["kind"] == "spot_check"}
    result = apply_reviews(AUDIT, filled(rows, **chosen), REGISTRY)
    changed = [r for r in result if r["decision"] == "overridden"]
    assert {r["record_id"] for r in changed} == set(chosen)
    assert all(r["final_npi"] == "1245319599" for r in changed)


def test_a_confirmed_spot_check_keeps_the_machine_answer() -> None:
    rows = queue(spot=2)
    chosen = {
        r["record_id"]: r["proposed_npi"] for r in rows if r["kind"] == "spot_check"
    }
    result = apply_reviews(AUDIT, filled(rows, **chosen), REGISTRY)
    assert {r["decision"] for r in result if r["record_id"] in chosen} == {"confirmed"}


def test_the_spot_check_estimates_how_often_accepted_answers_are_wrong() -> None:
    rows = queue(spot=2)
    spot = [r for r in rows if r["kind"] == "spot_check"]
    chosen = {
        spot[0]["record_id"]: spot[0]["proposed_npi"],
        spot[1]["record_id"]: "NONE",
    }
    estimate = spot_check_estimate(filled(rows, **chosen))
    assert estimate["checked"] == 2
    assert estimate["wrong"] == 1
    assert estimate["wrong_rate"] == 0.5
    assert estimate["low"] < 0.5 < estimate["high"]


def test_an_unreviewed_spot_check_is_not_counted() -> None:
    estimate = spot_check_estimate(queue(spot=2))
    assert estimate["checked"] == 0
    assert estimate["wrong_rate"] == 0.0


def test_labels_keep_the_latest_decision_for_each_record() -> None:
    old = [{"record_id": "a", "true_npi": "111", "reviewer": "x", "run_id": "r0"}]
    new = [
        {"record_id": "a", "true_npi": "222", "reviewer": "y", "run_id": "r1"},
        {"record_id": "b", "true_npi": "", "reviewer": "y", "run_id": "r1"},
    ]
    merged = merge_labels(old, new)
    assert {r["record_id"]: r["true_npi"] for r in merged} == {"a": "222", "b": ""}
