"""One value per field, with its source, date, confidence and band."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import pandas as pd

from npifinder.canonical.survivorship import (
    Bands,
    Canonical,
    map_specialty,
    survive,
)
from npifinder.stress import as_dicts

AS_OF = date(2026, 12, 21)
SPELLINGS = ("Family Medicine", "FAMILY MEDICINE", "Family Med")
TAXONOMY: dict[str, str] = dict.fromkeys(SPELLINGS, "Family Medicine")


def _record(record_id: str, system: str, **fields: str) -> dict[str, str]:
    row = {
        "record_id": record_id,
        "source_system": system,
        "npi": "",
        "first_name": "Maria",
        "middle_name": "",
        "last_name": "Lopez",
        "suffix": "",
        "credential": "MD",
        "specialty": "Family Medicine",
        "address": "9 Elm Avenue",
        "suite": "",
        "city": "Austin",
        "state": "TX",
        "zip": "78701",
        "phone": "512-555-0102",
        "source_date": "2026-11-01",
        "hours": "Mon-Fri",
        "accepting_new_patients": "Y",
    }
    row.update(fields)
    return row


def _run(
    records: Sequence[dict[str, str]],
    *,
    verified: Sequence[dict[str, str]] = (),
    groups: dict[str, str] | None = None,
    previous: pd.DataFrame | None = None,
    bands: Bands | None = None,
    registry_names: dict[str, dict[str, str]] | None = None,
    decisions: Sequence[dict[str, str]] = (),
) -> Canonical:
    frame = pd.DataFrame(list(records))
    matches = pd.DataFrame(
        [
            {"record_id": r["record_id"], "provider_id": "P1", "npi": "1000000012"}
            for r in records
        ]
    )
    systems = {r["source_system"] for r in [*records, *verified]}
    feeds = pd.DataFrame(
        [
            {"source_system": s, "feed_group": (groups or {}).get(s, s)}
            for s in sorted(systems)
        ]
    )
    columns = list(_record("", ""))
    return survive(
        frame,
        matches,
        pd.DataFrame(list(verified), columns=pd.Index(columns)),
        feeds,
        previous,
        AS_OF,
        bands or Bands(),
        taxonomy=TAXONOMY,
        registry_names=registry_names,
        decisions=decisions,
    )


def _lineage(result: Canonical, field: str) -> list[dict[str, str]]:
    return [r for r in as_dicts(result.lineage)[1] if r["field"] == field]


def _first(frame: pd.DataFrame) -> dict[str, str]:
    return as_dicts(frame)[1][0]


def test_a_verified_value_beats_a_newer_one() -> None:
    result = _run(
        [_record("R1", "A", source_date="2026-12-01", phone="512-555-9999")],
        verified=[_record("V1", "verified_roster", npi="1000000012")],
    )

    row = _lineage(result, "phone")[0]

    assert row["value"] == "512-555-0102"
    assert float(row["confidence"]) >= 0.95
    assert row["band"] == "active"


def test_the_latest_date_beats_the_larger_number_of_sources() -> None:
    old = [_record(f"R{i}", s, source_date="2026-01-05") for i, s in enumerate("AB")]

    result = _run([*old, _record("R9", "C", phone="512-555-7777")])

    assert _lineage(result, "phone")[0]["value"] == "512-555-7777"


def test_on_the_same_date_the_value_with_more_feed_groups_wins() -> None:
    result = _run(
        [
            _record("R1", "A", phone="512-555-0001"),
            _record("R2", "B", phone="512-555-0002"),
            _record("R3", "C", phone="512-555-0002"),
        ]
    )

    assert _lineage(result, "phone")[0]["value"] == "512-555-0002"


def test_copies_from_one_feed_group_count_once() -> None:
    result = _run(
        [
            _record("R1", "A", phone="512-555-0001"),
            _record("R2", "B", phone="512-555-0002"),
            _record("R3", "C", phone="512-555-0002"),
        ],
        groups={"B": "shared", "C": "shared"},
    )

    row = _lineage(result, "phone")[0]

    assert (row["value"], float(row["confidence"])) == ("512-555-0001", 0.5)


def test_confidence_halves_after_a_year() -> None:
    result = _run([_record("R1", "A", source_date="2025-01-01")])

    assert float(_lineage(result, "phone")[0]["confidence"]) == 0.5


def test_a_location_that_newer_sources_leave_out_loses_confidence() -> None:
    result = _run(
        [
            _record("R1", "A", source_date="2026-05-01", address="1 Old Road"),
            _record("R2", "B"),
        ]
    )

    old = next(r for r in _lineage(result, "address") if r["value"] == "1 Old Road")

    assert old["band"] == "historical"


def test_phone_and_hours_stay_with_their_location() -> None:
    result = _run(
        [
            _record("R1", "A"),
            _record(
                "R2",
                "B",
                address="5 Lake Road",
                city="Shreveport",
                state="LA",
                zip="71101",
                phone="318-555-0000",
                hours="Sat",
            ),
        ]
    )

    sites = {r["phone"]: r["hours"] for r in as_dicts(result.provider_at_location)[1]}

    assert sites == {"512-555-0102": "Mon-Fri", "318-555-0000": "Sat"}
    assert len(result.provider) == 1
    assert len(result.location) == 2


def test_a_blank_city_or_zip_does_not_make_a_second_location() -> None:
    result = _run(
        [_record("R1", "A"), _record("R2", "B", city="", zip="", address="9 ELM AVE")]
    )

    assert len(result.location) == 1
    assert _first(result.location)["city"] == "Austin"


def test_a_suite_typed_into_the_street_does_not_make_a_second_location() -> None:
    result = _run(
        [_record("R1", "A"), _record("R2", "B", address="9 Elm Avenue Ste 200")]
    )

    assert len(result.location) == 1
    assert len(result.provider_at_location) == 1


def test_one_stray_record_does_not_make_its_address_active() -> None:
    good = [_record(f"R{i}", s) for i, s in enumerate("ABCDEF")]
    stray = _record("R9", "Z", address="66 Wrong Way", source_date="2026-12-20")

    result = _run([*good, stray])

    band = next(
        r["band"] for r in _lineage(result, "address") if r["value"] == "66 Wrong Way"
    )
    assert band != "active"


def test_a_second_site_many_sources_report_is_not_historical() -> None:
    main = [_record(f"R{i}", s) for i, s in enumerate("ABCDEFG")]
    second = [
        _record(f"S{i}", s, address="4 Oak Street", city="Dallas", zip="75001")
        for i, s in enumerate("XYZ")
    ]

    result = _run([*main, *second])

    bands = {r["value"]: r["band"] for r in _lineage(result, "address")}
    assert bands["4 Oak Street"] == "active"


def test_a_provider_known_from_one_source_keeps_its_address_active() -> None:
    result = _run([_record("R1", "A")])

    assert _lineage(result, "address")[0]["band"] == "active"


def test_a_second_site_one_recent_source_reports_is_still_listed() -> None:
    main = [_record(f"R{i}", s) for i, s in enumerate("ABC")]
    second = _record("S1", "X", address="4 Oak Street", city="Dallas", zip="75001")

    result = _run([*main, second])

    place = next(
        r["entity_id"]
        for r in _lineage(result, "address")
        if r["value"] == "4 Oak Street"
    )
    rows = as_dicts(result.lineage)[1]
    assert {r["band"] for r in rows if r["entity_id"] == place} == {"unconfirmed"}


def test_a_site_that_three_newer_sources_leave_out_is_historical() -> None:
    main = [_record(f"R{i}", s) for i, s in enumerate("ABC")]
    second = _record(
        "S1",
        "X",
        address="4 Oak Street",
        city="Dallas",
        zip="75001",
        source_date="2026-01-05",
    )

    result = _run([*main, second])

    bands = {r["value"]: r["band"] for r in _lineage(result, "address")}
    assert bands["4 Oak Street"] == "historical"


def test_a_value_no_longer_sent_is_kept_as_historical() -> None:
    before = _run([_record("R1", "A", address="1 Old Road", phone="512-555-1111")])

    after = _run([_record("R1", "A")], previous=before.lineage)

    phones = {r["value"]: r["band"] for r in _lineage(after, "phone")}
    addresses = {r["value"]: r["band"] for r in _lineage(after, "address")}
    assert phones == {"512-555-0102": "active", "512-555-1111": "historical"}
    assert addresses["1 Old Road"] == "historical"
    assert len(after.location) == 2
    changes = {r["change"] for r in as_dicts(after.history)[1]}
    assert {"new", "historical"} <= changes


def test_a_changed_value_is_written_to_history() -> None:
    before = _run([_record("R1", "A")])

    after = _run([_record("R1", "A", phone="512-555-2222")], previous=before.lineage)

    changed = [r for r in as_dicts(after.history)[1] if r["change"] == "changed"]
    assert [(r["old_value"], r["new_value"]) for r in changed] == [
        ("512-555-0102", "512-555-2222")
    ]


def test_a_historical_value_resent_with_an_old_date_stays_historical() -> None:
    first = _run([_record("R1", "A", phone="512-555-1111", source_date="2026-01-05")])
    second = _run([_record("R1", "A")], previous=first.lineage)

    third = _run(
        [_record("R1", "A", phone="512-555-1111", source_date="2026-01-05")],
        previous=second.lineage,
    )

    bands = {r["value"]: r["band"] for r in _lineage(third, "phone")}
    assert bands["512-555-1111"] == "historical"


def test_every_lineage_row_has_source_date_confidence_and_band() -> None:
    result = _run([_record("R1", "A")])

    for row in as_dicts(result.lineage)[1]:
        assert row["value"]
        assert row["source_system"]
        assert row["source_date"]
        assert 0 <= float(row["confidence"]) <= 1
        assert row["band"] in {"active", "unconfirmed", "historical"}


def test_three_spellings_of_a_specialty_become_one() -> None:
    result = _run(
        [
            _record(f"R{i}", s, specialty=spelling)
            for i, (s, spelling) in enumerate(zip("ABC", SPELLINGS, strict=True))
        ]
    )

    assert [r["specialty"] for r in as_dicts(result.specialty)[1]] == [
        "Family Medicine"
    ]
    assert float(_lineage(result, "specialty")[0]["confidence"]) == 1


def test_an_unmapped_specialty_is_kept_and_listed() -> None:
    result = _run([_record("R1", "A", specialty="Fam Prac")])

    listed = [r["new_value"] for r in as_dicts(result.history)[1]]

    assert _first(result.specialty)["specialty"] == "Fam Prac"
    assert listed == ["Fam Prac"]
    assert map_specialty("Fam Prac", TAXONOMY) == "Fam Prac"


def test_bands_set_the_cutoffs() -> None:
    result = _run([_record("R1", "A")], bands=Bands(active=1.1, unconfirmed=0.4))

    assert _lineage(result, "phone")[0]["band"] == "unconfirmed"


def test_shuffled_input_gives_identical_output_even_on_a_tie() -> None:
    rows = [
        _record("R1", "A", phone="512-555-0002"),
        _record("R2", "B", phone="512-555-0001"),
        _record("R3", "C", address="5 Lake Road"),
    ]

    forward, backward = _run(rows), _run(rows[::-1])

    for name in ("lineage", "provider_at_location", "location", "provider"):
        assert as_dicts(getattr(forward, name)) == as_dicts(getattr(backward, name))
    assert "512-555-0001" in {r["value"] for r in _lineage(forward, "phone")}


def test_records_without_a_provider_are_left_out() -> None:
    frame = pd.DataFrame([_record("R1", "A")])
    matches = pd.DataFrame([{"record_id": "R1", "provider_id": "", "npi": ""}])
    feeds = pd.DataFrame([{"source_system": "A", "feed_group": "A"}])

    result = survive(
        frame,
        matches,
        pd.DataFrame(columns=frame.columns),
        feeds,
        None,
        AS_OF,
        taxonomy={},
    )

    assert result.provider.empty
    assert result.lineage.empty


def test_bridges_and_networks_cover_each_placed_record() -> None:
    result = _run([_record("R1", "A"), _record("R2", "B")])

    assert result.bridge_record_provider["record_id"].tolist() == ["R1", "R2"]
    assert result.bridge_record_location["record_id"].tolist() == ["R1", "R2"]
    assert result.network_link["network"].tolist() == ["A", "B"]


NPPES = {"1000000012": {"first_name": "Maria", "last_name": "Lopez"}}


def test_the_nppes_name_replaces_the_source_and_verified_spelling() -> None:
    wrong = _record("R1", "A", last_name="Lopes")
    verified = _record(
        "V1", "V", npi="1000000012", last_name="Lopes", source_date="2026-12-01"
    )

    result = _run([wrong], verified=[verified], registry_names=NPPES)

    assert _first(result.provider)["last_name"] == "Lopez"
    [row] = [r for r in _lineage(result, "last_name") if r["band"] != "historical"]
    assert (row["value"], row["source_system"], row["band"]) == (
        "Lopez",
        "nppes",
        "active",
    )
    # Dated by the field's own claims, so a later run over the same data agrees.
    assert row["source_date"] == "2026-12-01"


def test_a_name_a_reviewer_verified_beats_nppes() -> None:
    ruling = {
        "entity_id": "P1",
        "field": "last_name",
        "value": "Lopes",
        "decision": "verify",
        "decided_at": "2026-12-20",
    }

    result = _run(
        [_record("R1", "A", last_name="Lopes")],
        registry_names=NPPES,
        decisions=[ruling],
    )

    assert _first(result.provider)["last_name"] == "Lopes"


def test_a_retired_nppes_name_is_not_used() -> None:
    ruling = {
        "entity_id": "P1",
        "field": "last_name",
        "value": "Lopez",
        "decision": "retire",
        "decided_at": "2026-12-20",
    }

    result = _run(
        [_record("R1", "A", last_name="Lopes")],
        registry_names=NPPES,
        decisions=[ruling],
    )

    assert _first(result.provider)["last_name"] == "Lopes"


def test_without_an_npi_name_the_source_spelling_stays() -> None:
    result = _run([_record("R1", "A", last_name="Lopes")], registry_names={})

    assert _first(result.provider)["last_name"] == "Lopes"
