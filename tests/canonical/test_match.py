"""Each record gets one outcome, and doubtful ones are never merged silently."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd
import pytest
from factories import JR_NPI, LOPEZ_NPI, VALID_NPI, registry

from canonical.registries import npi
from npifinder.canonical.ids import provider_id
from npifinder.canonical.match import (
    MATCH_COLUMNS,
    match_records,
    score_partition,
)
from npifinder.llm import BudgetedClient, LLMError
from npifinder.matchers import BlockingKeys, ReferenceMatcher
from npifinder.stress import as_dicts, rows_to_frame


class Fake:
    """A model that always gives one answer, or always fails."""

    def __init__(self, choice: str = "1", confidence: str = "high") -> None:
        self.answer = {"choice": choice, "confidence": confidence, "reason": "r"}
        self.calls = 0

    def choose(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        if self.answer["choice"] == "boom":
            raise LLMError("service unavailable")
        return dict(self.answer)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.0] for _ in texts]


def record(record_id: str, **fields: str) -> dict[str, str]:
    row = {
        "record_id": record_id,
        "source_system": "A",
        "npi": "",
        "first_name": "Maria",
        "middle_name": "",
        "last_name": "Lopez",
        "suffix": "",
        "credential": "",
        "specialty": "Pediatrics",
        "address": "9 Elm Avenue",
        "suite": "",
        "city": "Austin",
        "state": "TX",
        "zip": "78701",
        "phone": "512-555-0102",
        "source_date": "2026-11-01",
    }
    row.update(fields)
    return row


# Robert Patel with no suffix fits both the father and the son.
def borderline(record_id: str = "B1") -> dict[str, str]:
    return record(
        record_id,
        first_name="Robert",
        last_name="Patel",
        specialty="Cardiology",
        address="12 Oak Street",
        city="Dallas",
        zip="75001",
        phone="214-555-0101",
    )


def stranger(record_id: str = "S1", **fields: str) -> dict[str, str]:
    values = {
        "first_name": "Zebulon",
        "last_name": "Quist",
        "address": "77 Far Road",
        "phone": "512-555-7777",
        "zip": "78799",
    }
    return record(record_id, **(values | fields))


def run(
    records: list[dict[str, str]], client: Any = None, **options: Any
) -> dict[str, dict[str, str]]:
    matches, _ = match_records(
        pd.DataFrame(records), registry(), client=client, **options
    )
    assert list(matches.columns) == list(MATCH_COLUMNS)
    return {r["record_id"]: r for r in as_dicts(matches)[1]}


def test_a_valid_npi_is_taken_as_it_is() -> None:
    row = run([record("R1", npi=LOPEZ_NPI)])["R1"]

    assert row["outcome"] == "valid_npi"
    assert row["provider_id"] == provider_id(LOPEZ_NPI)


def test_a_clear_match_needs_no_model() -> None:
    client = Fake()

    row = run([record("R1")], client)["R1"]

    assert (row["outcome"], row["npi"], client.calls) == ("match", LOPEZ_NPI, 0)


def test_a_confident_model_pick_is_a_match() -> None:
    row = run([borderline()], Fake("1"))["B1"]

    assert row["outcome"] == "match"
    assert row["npi"] in {VALID_NPI, JR_NPI}
    assert row["method"] == "adjudicator"


@pytest.mark.parametrize(
    "client",
    [None, Fake("1", "medium"), Fake("none"), Fake("none", "low"), Fake("boom")],
    ids=["no client", "medium pick", "confident none", "doubtful none", "error"],
)
def test_anything_doubtful_goes_to_review(client: Fake | None) -> None:
    row = run([borderline()], client)["B1"]

    assert (row["outcome"], row["provider_id"]) == ("needs_review", "")
    assert row["reason"]
    assert set(row["candidates"].split(";")) >= {VALID_NPI, JR_NPI}


def test_a_spent_budget_sends_the_rest_to_review_and_finishes() -> None:
    client = BudgetedClient(Fake("1"), 1)

    other = borderline("B2") | {"phone": "214-555-0199"}
    rows = run([borderline("B1"), other], client)

    assert [rows[i]["outcome"] for i in ("B1", "B2")] == ["match", "needs_review"]


def test_records_with_no_candidate_are_clustered() -> None:
    rows = run([stranger("S1"), stranger("S2")])

    assert rows["S1"]["outcome"] == rows["S2"]["outcome"] == "clustered"
    assert rows["S1"]["provider_id"] == rows["S2"]["provider_id"]


def test_cross_state_same_name_and_phone_goes_to_review() -> None:
    moved = record("R1", state="LA", city="Shreveport", zip="71101")

    row = run([moved])["R1"]

    assert row["outcome"] == "needs_review"
    assert row["candidates"] == LOPEZ_NPI
    assert "another state" in row["reason"]


def test_every_record_has_exactly_one_row() -> None:
    records = [record("R1", npi=LOPEZ_NPI), borderline(), stranger()]

    assert sorted(run(records)) == ["B1", "R1", "S1"]


def test_a_partitioned_run_gives_the_same_matches_and_ids() -> None:
    records = pd.DataFrame(
        [
            record("R1", npi=LOPEZ_NPI),
            record("R2"),
            borderline(),
            stranger(),
            stranger("S2", state="OK", city="Tulsa"),
        ]
    )

    whole = match_records(records, registry())[0]
    split = match_records(records, registry(), partition_by_state=True)[0]

    assert as_dicts(split) == as_dicts(whole)


def test_previous_ids_are_kept() -> None:
    previous = pd.DataFrame(
        [{"record_id": "R1", "provider_id": "Pold", "first_seen": "2026-01-01"}]
    )

    row = run([record("R1", npi=LOPEZ_NPI)], previous=previous)["R1"]

    assert row["provider_id"] == "Pold"


def _without(*numbers: str) -> pd.DataFrame:
    """The registry with these NPIs deactivated."""
    held = registry()
    held["status"] = ["deactivated" if n in numbers else "active" for n in held["npi"]]
    return held


def test_a_rule_match_to_a_deactivated_npi_goes_to_review() -> None:
    matches, _ = match_records(pd.DataFrame([record("R1")]), _without(LOPEZ_NPI))

    row = as_dicts(matches)[1][0]
    assert (row["outcome"], row["npi"], row["provider_id"]) == ("needs_review", "", "")
    assert row["reason"] == "the matched NPI is deactivated"
    assert LOPEZ_NPI in row["candidates"].split(";")


def test_a_model_match_to_a_deactivated_npi_goes_to_review() -> None:
    held = _without(VALID_NPI, JR_NPI)

    matches, _ = match_records(pd.DataFrame([borderline()]), held, client=Fake("1"))

    row = as_dicts(matches)[1][0]
    assert (row["outcome"], row["npi"]) == ("needs_review", "")
    assert row["reason"] == "the matched NPI is deactivated"


def _count_lookups(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, int]]:
    """Note each search: its source, its record and how many rows it compared."""
    lookups: list[tuple[str, str, int]] = []
    original = ReferenceMatcher._ranked  # pyright: ignore[reportPrivateUsage]

    def counting(
        self: ReferenceMatcher,
        row: dict[str, str],
        keys: BlockingKeys | None = None,
    ) -> list[tuple[str, float, dict[str, str]]]:
        blocks = self._blocks  # pyright: ignore[reportPrivateUsage]
        compared = len(blocks.candidates(row, keys))
        lookups.append((self.name, row["record_id"], compared))
        return original(self, row, keys)

    monkeypatch.setattr(ReferenceMatcher, "_ranked", counting)
    return lookups


def _in_the_pool(lookups: list[tuple[str, str, int]]) -> list[int]:
    return [compared for name, _, compared in lookups if name == "pool"]


def _search(unplaced: dict[str, str], held: dict[str, str]) -> None:
    """Score one record with ``held`` as the only record that has a usable NPI."""
    score_partition(pd.DataFrame([unplaced]), registry(), pd.DataFrame([held]))


def test_a_clear_record_is_searched_once_per_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lookups = _count_lookups(monkeypatch)

    run([record("R1")])

    assert sorted((name, i) for name, i, _ in lookups) == [
        ("pool", "R1"),
        ("registry", "R1"),
    ]


def test_a_clear_record_is_not_compared_on_initials_in_the_pool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lookups = _count_lookups(monkeypatch)
    # Mona Lee shares only state and initials with Maria Lopez.
    held = stranger(npi=VALID_NPI, first_name="Mona", last_name="Lee")

    _search(record("R1"), held)

    assert _in_the_pool(lookups) == [0]


def test_an_unclear_record_is_searched_in_the_pool_again_on_every_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lookups = _count_lookups(monkeypatch)
    # Rita Pym shares only state and initials with Robert Patel.
    held = stranger(npi=VALID_NPI, first_name="Rita", last_name="Pym")

    _search(borderline(), held)

    assert _in_the_pool(lookups) == [0, 1]
    assert [name for name, _, _ in lookups].count("registry") == 1


def test_identical_records_are_searched_once_and_each_gets_a_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lookups = _count_lookups(monkeypatch)
    # Where a record came from and when is not compared.
    copy = record("R2", source_system="B", source_date="2025-01-01")

    rows = run([record("R1"), copy, record("R3", first_name="MARIA")])

    assert {i for _, i, _ in lookups} == {"R1"}
    assert sorted(rows) == ["R1", "R2", "R3"]
    assert {(r["outcome"], r["npi"]) for r in rows.values()} == {("match", LOPEZ_NPI)}


def test_identical_doubtful_records_ask_the_model_once() -> None:
    client = Fake("1")

    rows = run([borderline("B1"), borderline("B2")], client)

    assert client.calls == 1
    assert rows["B1"] | {"record_id": "B2"} == rows["B2"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("first_name", "Mary"),
        ("middle_name", "Q"),
        ("last_name", "Lopes"),
        ("suffix", "Jr"),
        ("specialty", "Cardiology"),
        ("address", "11 Elm Avenue"),
        ("state", "OK"),
        ("zip", "78702"),
        ("phone", "512-555-0199"),
    ],
)
def test_records_that_differ_in_a_compared_field_are_searched_apart(
    monkeypatch: pytest.MonkeyPatch, field: str, value: str
) -> None:
    lookups = _count_lookups(monkeypatch)

    run([record("R1"), record("R2") | {field: value}])

    assert {i for _, i, _ in lookups} == {"R1", "R2"}


def test_the_registry_is_not_searched_on_initials_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compared: dict[str, int] = {}
    original = ReferenceMatcher._ranked  # pyright: ignore[reportPrivateUsage]

    def counting(
        self: ReferenceMatcher,
        row: dict[str, str],
        keys: BlockingKeys | None = None,
    ) -> list[tuple[str, float, dict[str, str]]]:
        compared[self.name] = len(self.clue_rows(row))
        return original(self, row, keys)

    monkeypatch.setattr(ReferenceMatcher, "_ranked", counting)

    # Ramona Price shares only state and initials with Robert Patel.
    run([stranger(first_name="Ramona", last_name="Price")])

    assert compared["registry"] == 0


def test_a_doubtful_record_keeps_each_candidate_score() -> None:
    row = run([borderline()])["B1"]

    scores = dict(p.split(":") for p in row["candidate_scores"].split(";"))
    assert set(scores) == set(row["candidates"].split(";"))
    assert all(0 < float(s) <= 1 for s in scores.values())
    assert row["leaning"] == ""


def test_a_pick_too_doubtful_to_accept_is_kept_for_the_reviewer() -> None:
    row = run([borderline()], Fake("1", "medium"))["B1"]

    assert row["outcome"] == "needs_review"
    assert row["leaning"] == row["candidates"].split(";")[0]
    assert row["confidence"] == "medium"


def test_an_accepted_match_leans_nowhere() -> None:
    assert run([record("R1")])["R1"]["leaning"] == ""


# A second NPPES entry with the same name, street and phone as Maria Lopez.
TWIN_NPI = npi(500)


def _with_twin() -> pd.DataFrame:
    columns, rows = as_dicts(registry())
    twin = next(r for r in rows if r["npi"] == LOPEZ_NPI) | {"npi": TWIN_NPI}
    return rows_to_frame(columns, [*rows, twin])


def _twin_run(*records: dict[str, str], client: Fake) -> dict[str, str]:
    matches, _ = match_records(pd.DataFrame(records), _with_twin(), client=client)
    return next(r for r in as_dicts(matches)[1] if r["record_id"] == "R1")


@pytest.mark.parametrize("carried", [LOPEZ_NPI, TWIN_NPI])
def test_look_alike_entries_take_the_npi_other_records_carry(carried: str) -> None:
    client = Fake("1")

    row = _twin_run(record("R1"), record("R2", npi=carried), client=client)

    assert (row["outcome"], row["npi"], client.calls) == ("match", carried, 0)


@pytest.mark.parametrize("carried", [(), (LOPEZ_NPI, TWIN_NPI)], ids=["none", "both"])
def test_look_alike_entries_the_records_cannot_settle_go_to_a_person(
    carried: tuple[str, ...],
) -> None:
    client = Fake("1")
    others = [record(f"R{i}", npi=n) for i, n in enumerate(carried, start=2)]

    row = _twin_run(record("R1"), *others, client=client)

    assert (row["outcome"], row["npi"], client.calls) == ("needs_review", "", 0)
    assert "look alike" in row["reason"]
    assert set(row["candidates"].split(";")) == {LOPEZ_NPI, TWIN_NPI}


def test_a_surname_alone_is_not_matched_to_a_different_surname() -> None:
    """Street, phone and specialty alone would give this record Maria Lopez."""
    row = run([record("R1", first_name="", last_name="Ortiz")])["R1"]

    assert (row["outcome"], row["npi"]) == ("needs_review", "")
    assert LOPEZ_NPI in row["candidates"].split(";")


@pytest.mark.parametrize(
    "fields",
    [
        {"first_name": "Mario"},
        {"first_name": "Daria"},
        {"address": "11 Elm Avenue"},
        {"first_name": "", "address": "", "zip": "", "phone": ""},
    ],
    ids=[
        "another first name",
        "another first letter",
        "another house number",
        "a surname alone",
    ],
)
def test_a_doubtful_rule_match_is_not_accepted(fields: dict[str, str]) -> None:
    row = run([record("R1", **fields)])["R1"]

    assert (row["outcome"], row["npi"]) == ("needs_review", "")
    assert LOPEZ_NPI in row["candidates"].split(";")


def test_a_doubtful_rule_match_is_put_to_the_model() -> None:
    client = Fake("1")

    row = run([record("R1", first_name="Mario")], client=client)["R1"]

    assert (client.calls, row["method"]) == (1, "adjudicator")


@pytest.mark.parametrize(
    "fields",
    [
        {"first_name": "M"},
        {"first_name": ""},
        {"first_name": "Mraia"},
        {"first_name": "Mara"},
        {"first_name": "Marla"},
        {"address": "400 Birch Lane", "phone": "737-555-0199", "zip": "78750"},
    ],
    ids=[
        "an initial",
        "no first name, same address",
        "two letters swapped",
        "a letter missing",
        "a letter wrong",
        "moved",
    ],
)
def test_enough_evidence_is_still_a_rule_match(fields: dict[str, str]) -> None:
    row = run([record("R1", **fields)])["R1"]

    assert (row["outcome"], row["npi"]) == ("match", LOPEZ_NPI)


def test_another_road_is_not_taken_for_a_neighbouring_house() -> None:
    fields = {
        "first_name": "Robert",
        "last_name": "Patel",
        "suffix": "Jr",
        "specialty": "Cardiology",
        "address": "400 Birch Lane",
        "city": "Dallas",
        "zip": "75001",
        "phone": "214-555-0101",
    }

    row = run([record("R1", **fields)])["R1"]

    assert (row["outcome"], row["npi"]) == ("match", JR_NPI)


def test_a_name_that_another_provider_holds_is_not_taken_for_a_typo() -> None:
    providers = as_dicts(registry())[1]
    other = providers[0] | {
        "npi": npi(987),
        "first_name": "Mara",
        "last_name": "Quist",
        "phone": "512-555-8888",
    }

    matches, _ = match_records(
        pd.DataFrame([record("R1", first_name="Mara")]),
        pd.DataFrame([*providers, other]),
    )

    assert as_dicts(matches)[1][0]["outcome"] == "needs_review"
