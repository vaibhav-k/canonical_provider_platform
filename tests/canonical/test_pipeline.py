"""Full runs, incremental runs and reviewer decisions agree with one another."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from typing import Any

import pandas as pd
import pytest
from factories import LOPEZ_NPI, VALID_NPI, registry

from npifinder.canonical.contracts import ContractError, check
from npifinder.canonical.decisions import (
    DECISION_COLUMNS,
    fact_item,
    validate_decision,
)
from npifinder.canonical.ids import location_id, provider_id
from npifinder.canonical.incremental import apply_decisions, run_incremental
from npifinder.canonical.pipeline import Run, run_full
from npifinder.canonical.slice import RECORD_COLUMNS, Slice
from npifinder.schema import ANSWER_KEY_COLUMNS
from npifinder.stress import as_dicts, rows_to_frame

DAY = date(2026, 12, 21)
LATER = date(2027, 1, 4)


class Fake:
    """A model that is never sure, and counts how often it is asked."""

    def __init__(self) -> None:
        self.calls = 0

    def choose(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        return {"choice": "1", "confidence": "medium", "reason": "close"}

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.0] for _ in texts]


def _record(record_id: str, **fields: str) -> dict[str, str]:
    row = dict.fromkeys(RECORD_COLUMNS, "")
    row.update(
        record_id=record_id,
        source_system="A",
        first_name="Maria",
        last_name="Lopez",
        npi=LOPEZ_NPI,
        specialty="PEDIATRICS",
        address="9 Elm Avenue",
        city="Austin",
        state="TX",
        zip="78701",
        phone="512-555-0102",
        source_date="2026-11-01",
    )
    row.update(fields)
    return row


BORDERLINE = {
    "npi": "",
    "first_name": "Robert",
    "last_name": "Patel",
    "specialty": "Cardiology",
    "address": "12 Oak Street",
    "city": "Dallas",
    "zip": "75001",
    "phone": "214-555-0101",
}


def _rows() -> list[dict[str, str]]:
    return [
        _record("R1"),
        _record("R2", source_system="B"),
        _record(
            "R3", npi=VALID_NPI, **{k: v for k, v in BORDERLINE.items() if k != "npi"}
        ),
        _record("B1", **BORDERLINE),
    ]


def _inputs(rows: list[dict[str, str]]) -> Slice:
    empty = rows_to_frame(RECORD_COLUMNS, [])
    feeds = pd.DataFrame(
        [{"source_system": s, "feed_group": s} for s in ("A", "B", "C")]
    )
    return Slice(
        records=rows_to_frame(RECORD_COLUMNS, rows),
        verified=empty,
        holdout=empty,
        answer_key=rows_to_frame(ANSWER_KEY_COLUMNS, []),
        feeds=feeds,
        taxonomy={"PEDIATRICS": "Pediatrics", "Cardiology": "Cardiology"},
        registry=registry(),
    )


def _full(
    rows: list[dict[str, str]] | None = None,
    *,
    client: Fake | None = None,
    as_of: date = DAY,
    previous: Run | None = None,
    decisions: pd.DataFrame | None = None,
) -> Run:
    return run_full(
        _inputs(rows or _rows()),
        registry=registry(),
        client=client,
        as_of=as_of,
        previous=previous,
        decisions=decisions,
    )


def _decisions(*rows: tuple[str, str, str, str]) -> pd.DataFrame:
    return rows_to_frame(
        list(DECISION_COLUMNS),
        [
            {
                "item_id": item,
                "kind": kind,
                "decision": decision,
                "chosen_id": chosen,
                "note": "checked",
                "reviewer": "asha",
                "decided_at": "2026-12-22",
            }
            for item, kind, decision, chosen in rows
        ],
    )


def _matches(run: Run) -> dict[str, dict[str, str]]:
    return {r["record_id"]: r for r in as_dicts(run.matches)[1]}


def _phone_item(run: Run) -> str:
    place = location_id("9 Elm Avenue", "Austin", "TX", "78701")
    site = f"{provider_id(LOPEZ_NPI)}|{place}"
    assert site in set(run.canonical.lineage["entity_id"])
    return fact_item(site, "phone", "512-555-0102")


def _phone_row(run: Run) -> dict[str, str]:
    return next(
        r
        for r in as_dicts(run.canonical.lineage)[1]
        if r["field"] == "phone" and r["value"] == "512-555-0102"
    )


def _same_tables(a: Run, b: Run) -> None:
    for name in (
        "provider",
        "location",
        "provider_at_location",
        "specialty",
        "lineage",
        "network_link",
        "bridge_record_provider",
        "bridge_record_location",
    ):
        left = as_dicts(getattr(a.canonical, name))[1]
        right = as_dicts(getattr(b.canonical, name))[1]
        assert sorted(map(str, left)) == sorted(map(str, right)), name
    assert as_dicts(a.matches) == as_dicts(b.matches)


def test_a_full_run_places_records_and_lists_the_rest() -> None:
    run = _full()

    assert _matches(run)["B1"]["outcome"] == "needs_review"
    assert run.exceptions["record_id"].tolist() == ["B1"]
    assert run.summary["needs_review"] == 1
    assert "Pediatrics" in set(run.canonical.specialty["specialty"])


def test_frames_match_contracts_for_full_and_incremental_runs() -> None:
    first = _full()
    delta = rows_to_frame(RECORD_COLUMNS, [_record("R1", phone="512-555-9999")])
    second = run_incremental(
        first,
        delta,
        inputs=first.inputs,
        registry=registry(),
        client=None,
        decisions=_decisions(),
        as_of=LATER,
    )

    check(first)
    check(second)


def test_a_broken_frame_is_reported() -> None:
    run = _full()
    run.matches["outcome"] = "maybe"

    with pytest.raises(ContractError, match="outcome"):
        check(run)


def test_incremental_equals_a_full_run_over_the_union() -> None:
    first = _full(client=Fake())
    changed = _record("R1", phone="512-555-9999", source_date="2027-01-03")
    added = _record("R4", source_system="C")
    delta = rows_to_frame(RECORD_COLUMNS, [changed, added])

    step = run_incremental(
        first,
        delta,
        inputs=first.inputs,
        registry=registry(),
        client=Fake(),
        decisions=_decisions(),
        as_of=LATER,
    )
    union = [changed, *_rows()[1:], added]
    again = _full(union, client=Fake(), as_of=LATER, previous=first)

    _same_tables(step, again)
    assert step.summary["affected_providers"] == 1


def test_an_unchanged_record_is_not_put_to_the_model_again() -> None:
    client = Fake()
    first = _full(client=client)

    run_incremental(
        first,
        rows_to_frame(RECORD_COLUMNS, []),
        inputs=first.inputs,
        registry=registry(),
        client=client,
        decisions=_decisions(),
        as_of=LATER,
    )

    assert client.calls == 1


def test_value_ageing_past_365_days_is_rescored_without_new_data() -> None:
    first = _full()

    later = run_incremental(
        first,
        rows_to_frame(RECORD_COLUMNS, []),
        inputs=first.inputs,
        registry=registry(),
        client=None,
        decisions=_decisions(),
        as_of=date(2027, 12, 1),
    )

    assert float(_phone_row(later)["confidence"]) == 0.5
    assert later.summary["affected_providers"] == 2


def test_reruns_change_no_id() -> None:
    first = _full()

    second = _full(previous=first, as_of=LATER)

    assert as_dicts(second.matches) == as_dicts(first.matches)
    assert second.canonical.provider["first_seen"].tolist() == [DAY.isoformat()] * 2


def test_a_match_decision_places_the_record_and_is_logged() -> None:
    decided = apply_decisions(_full(), _decisions(("B1", "match", "match", VALID_NPI)))

    row = _matches(decided)["B1"]
    logged = [r for r in as_dicts(decided.canonical.history)[1] if r["reviewer"]]
    assert (row["outcome"], row["provider_id"]) == ("match", provider_id(VALID_NPI))
    assert [(r["reviewer"], r["decided_at"]) for r in logged] == [
        ("asha", "2026-12-22")
    ]
    assert decided.exceptions.empty


def test_not_in_nppes_creates_a_provider_that_a_later_run_keeps() -> None:
    decisions = _decisions(("B1", "match", "new_provider", ""))

    decided = apply_decisions(_full(), decisions)
    again = _full(previous=decided, decisions=decisions, as_of=LATER)

    assert _matches(decided)["B1"]["provider_id"] == provider_id("B1")
    assert _matches(again)["B1"]["provider_id"] == provider_id("B1")


def test_verify_makes_a_fact_verified_and_retire_makes_it_historical() -> None:
    first = _full()
    item = _phone_item(first)

    verified = apply_decisions(first, _decisions((item, "fact", "verify", "")))
    retired = apply_decisions(first, _decisions((item, "fact", "retire", "")))

    assert float(_phone_row(verified)["confidence"]) >= 0.95
    assert _phone_row(retired)["band"] == "historical"
    changes = {r["change"] for r in as_dicts(retired.canonical.history)[1]}
    assert "historical" in changes


def test_a_decision_survives_the_next_full_run() -> None:
    first = _full()
    decisions = _decisions((_phone_item(first), "fact", "retire", ""))
    decided = apply_decisions(first, decisions)

    again = _full(previous=decided, decisions=decisions, as_of=LATER)

    assert _phone_row(again)["band"] == "historical"


@pytest.mark.parametrize(
    ("kind", "decision", "chosen"),
    [
        ("match", "verify", ""),
        ("fact", "match", ""),
        ("match", "match", ""),
        ("match", "match", "1234567894"),
        ("match", "new_provider", VALID_NPI),
        ("fact", "retire", VALID_NPI),
        ("other", "match", VALID_NPI),
    ],
)
def test_invalid_decisions_are_refused(kind: str, decision: str, chosen: str) -> None:
    with pytest.raises(ValueError, match=r"decision|NPI"):
        validate_decision(kind, decision, chosen, {VALID_NPI})


@pytest.mark.parametrize("item", ["ZZ", "nobody#phone#1"])
def test_a_decision_about_an_unknown_item_is_refused(item: str) -> None:
    kind, decision = ("fact", "retire") if "#" in item else ("match", "new_provider")

    with pytest.raises(ValueError, match="unknown"):
        apply_decisions(_full(), _decisions((item, kind, decision, "")))


def test_a_decision_needs_a_reviewer() -> None:
    decisions = _decisions(("B1", "match", "new_provider", ""))
    decisions["reviewer"] = " "

    with pytest.raises(ValueError, match="reviewer"):
        apply_decisions(_full(), decisions)


def test_a_changed_nppes_name_reaches_an_incremental_run() -> None:
    first = _full()
    renamed = registry()
    renamed["last_name"] = [
        "Lopez-Diaz" if name == "Lopez" else name for name in renamed["last_name"]
    ]
    empty = rows_to_frame(RECORD_COLUMNS, [])

    second = run_incremental(
        first,
        empty,
        inputs=first.inputs,
        registry=renamed,
        client=None,
        decisions=_decisions(),
        as_of=DAY,
    )
    whole = run_full(
        _inputs(_rows()), registry=renamed, client=None, as_of=DAY, previous=first
    )

    assert "Lopez-Diaz" in set(second.canonical.provider["last_name"])
    _same_tables(second, whole)


def test_a_decision_undone_and_made_again_brings_the_provider_back_active() -> None:
    decisions = _decisions(("B1", "match", "new_provider", ""))
    decided = apply_decisions(_full(), decisions)
    undone = apply_decisions(decided, _decisions())

    again = apply_decisions(undone, decisions)

    own = provider_id("B1")
    for table in ("provider_at_location", "specialty", "lineage"):
        column = "entity_id" if table == "lineage" else "provider_id"
        bands = {
            r["band"]
            for r in as_dicts(getattr(again.canonical, table))[1]
            if r[column].startswith(own)
        }
        assert bands == {"active"}, table


def _twins(**second: str) -> list[dict[str, str]]:
    """The usual rows, with a second source record of the borderline person."""
    rows = _rows()
    first = next(r for r in rows if r["record_id"] == "B1")
    return [*rows, first | {"record_id": "B2", "source_system": "B"} | second]


def _new_providers(rows: list[dict[str, str]]) -> dict[str, str]:
    """Record id to provider id after both are decided as a new provider."""
    decisions = _decisions(
        ("B2", "match", "new_provider", ""), ("B1", "match", "new_provider", "")
    )
    decided = apply_decisions(_full(rows), decisions)
    again = _full(rows, previous=decided, decisions=decisions, as_of=LATER)
    placed = {k: v["provider_id"] for k, v in _matches(decided).items()}
    assert {k: v["provider_id"] for k, v in _matches(again).items()} == placed
    return placed


@pytest.mark.parametrize(
    "second", [{}, {"specialty": ""}, {"address": "12  OAK STREET."}]
)
def test_look_alike_new_providers_share_one_id(second: dict[str, str]) -> None:
    placed = _new_providers(_twins(**second))

    assert placed["B1"] == placed["B2"] == provider_id("B1")


@pytest.mark.parametrize(
    "second",
    [
        {"phone": "512-555-0199"},
        {"first_name": "Roberta"},
        {"suffix": "Jr"},
        {"specialty": "PEDIATRICS"},
    ],
)
def test_new_providers_that_differ_stay_apart(second: dict[str, str]) -> None:
    placed = _new_providers(_twins(**second))

    assert (placed["B1"], placed["B2"]) == (provider_id("B1"), provider_id("B2"))


def test_records_without_a_phone_are_never_grouped() -> None:
    rows = [
        r | {"phone": ""} if r["record_id"] in {"B1", "B2"} else r for r in _twins()
    ]

    placed = _new_providers(rows)

    assert placed["B1"] != placed["B2"]
