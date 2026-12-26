"""The accuracy, merge and reconciliation figures, on hand-built tables."""

from __future__ import annotations

import json
from datetime import date
from functools import cache
from pathlib import Path

import pytest

from canonical.registries import big_registry, npi
from npifinder.canonical import cli
from npifinder.canonical.evaluate import (
    accuracy_gate,
    baseline,
    compare_approaches,
    field_accuracy,
    merge_errors,
    reconcile,
    report,
    tune_bands,
    wrong_npis,
)
from npifinder.canonical.ids import location_id, provider_id
from npifinder.canonical.pipeline import Run, run_full
from npifinder.canonical.slice import RECORD_COLUMNS, Slice, build_slice
from npifinder.canonical.survivorship import COLUMNS, Bands, Canonical
from npifinder.schema import ANSWER_KEY_COLUMNS
from npifinder.stress import as_dicts, rows_to_frame

NPI = npi(1)
PROVIDER = provider_id(NPI)
HOME = location_id("9 Elm Avenue", "Austin", "TX", "78701")
OTHER = location_id("4 Oak Street", "Dallas", "TX", "75001")


def _record(record_id: str, **fields: str) -> dict[str, str]:
    row = dict.fromkeys(RECORD_COLUMNS, "") | {
        "record_id": record_id,
        "source_system": "A",
        "npi": NPI,
        "specialty": "Pediatrics",
        "address": "9 Elm Avenue",
        "city": "Austin",
        "state": "TX",
        "zip": "78701",
        "phone": "512-555-0102",
        "hours": "Mon-Fri 08:00-17:00",
        "accepting_new_patients": "Y",
        "source_date": "2026-11-01",
    }
    return row | fields


def _canonical(**tables: list[dict[str, str]]) -> Canonical:
    return Canonical(
        **{
            name: rows_to_frame(columns, tables.get(name, []))
            for name, columns in COLUMNS.items()
        }
    )


def _truth() -> list[dict[str, str]]:
    return [_record("T1")]


def _site(location: str, phone: str, band: str = "active") -> dict[str, str]:
    return dict.fromkeys(COLUMNS["provider_at_location"], "") | {
        "provider_id": PROVIDER,
        "location_id": location,
        "phone": phone,
        "hours": "Mon-Fri 08:00-17:00",
        "accepting_new_patients": "N",
        "band": band,
    }


def test_field_accuracy_compares_each_field_with_the_holdout() -> None:
    provider = dict.fromkeys(COLUMNS["provider"], "")
    provider.update(provider_id=PROVIDER, npi=NPI)
    canonical = _canonical(
        provider=[provider],
        provider_at_location=[
            _site(HOME, "(512) 555-0102"),
            _site(OTHER, "214-555-0000"),
        ],
        specialty=[
            {"provider_id": PROVIDER, "specialty": "PEDIATRICS", "band": "active"}
        ],
    )
    found = field_accuracy(canonical, rows_to_frame(RECORD_COLUMNS, _truth()))
    assert found == {
        "location": 1.0,
        "location_precision": 0.5,
        "phone": 1.0,
        "specialty": 1.0,
        "hours": 1.0,
        "accepting_new_patients": 0.0,
    }


def test_a_provider_that_is_missing_counts_as_wrong() -> None:
    found = field_accuracy(_canonical(), rows_to_frame(RECORD_COLUMNS, _truth()))
    assert found["location"] == 0.0
    assert found["specialty"] == 0.0


def test_the_baseline_takes_the_newest_record_of_a_site() -> None:
    records = [
        _record("R1", phone="111-111-1111", source_date="2026-10-01"),
        _record("R2", phone="222-222-2222", source_date="2026-11-01"),
        _record("R3", npi="", phone="333-333-3333", source_date="2026-12-01"),
    ]
    built = baseline(
        rows_to_frame(RECORD_COLUMNS, records), rows_to_frame(RECORD_COLUMNS, [])
    )
    assert [r["phone"] for r in as_dicts(built.provider_at_location)[1]] == [
        "222-222-2222"
    ]
    assert as_dicts(built.provider)[1][0]["npi"] == NPI


def _match(record_id: str, provider: str, outcome: str) -> dict[str, str]:
    return {"record_id": record_id, "provider_id": provider, "outcome": outcome}


def _key(record_id: str, true: str, status: str) -> dict[str, str]:
    row = dict.fromkeys(ANSWER_KEY_COLUMNS, "")
    row.update(record_id=record_id, true_provider_id=true, npi_status=status)
    return row


def test_merge_errors_are_measured_on_records_without_an_npi() -> None:
    matches = [
        _match("R1", "Pa", "valid_npi"),
        _match("R2", "Pb", "valid_npi"),
        _match("H1", "Pa", "match"),
        _match("H2", "Pb", "match"),
        _match("H3", "Pc", "no_match"),
        _match("H4", "", "needs_review"),
    ]
    key = [
        _key("R1", "A", "valid"),
        _key("R2", "B", "valid"),
        _key("H1", "A", "missing"),
        _key("H2", "A", "missing"),
        _key("H3", "A", "invalid_checksum"),
        _key("H4", "B", "missing"),
    ]
    wrong, missed = merge_errors(
        rows_to_frame(["record_id", "provider_id", "outcome"], matches),
        rows_to_frame(list(ANSWER_KEY_COLUMNS), key),
    )
    # H2 sits with the wrong provider, one of the two merged. H2 and H3 are missed;
    # H4 waits for a reviewer and is neither.
    assert wrong == 0.5
    assert missed == 0.5


def _confident(value: str, confidence: str) -> dict[str, str]:
    return {
        "entity_id": f"{PROVIDER}|{HOME}",
        "field": "phone",
        "value": value,
        "source_system": "A",
        "source_date": "2026-11-01",
        "confidence": confidence,
        "band": "active",
    }


def test_bands_are_chosen_from_the_holdout() -> None:
    lineage = [
        _confident("512-555-0102", "0.9"),
        _confident("512-555-0102", "0.6"),
        _confident("000-000-0000", "0.5"),
        _confident("512-555-0102", "0.3"),
        _confident("000-000-0000", "0.2"),
        _confident("000-000-0000", "0.1"),
    ]
    found = tune_bands(
        _canonical(lineage=lineage), rows_to_frame(RECORD_COLUMNS, _truth())
    )
    assert found == Bands(active=0.6, unconfirmed=0.3)


def test_a_site_the_holdout_does_not_have_counts_against_its_confidence() -> None:
    wrong = _confident("512-555-0102", "0.9") | {
        "entity_id": f"{PROVIDER}|{OTHER}",
        "field": "location",
        "value": OTHER,
    }
    right = _confident("512-555-0102", "0.5") | {"field": "location", "value": HOME}
    found = tune_bands(
        _canonical(lineage=[wrong, right]), rows_to_frame(RECORD_COLUMNS, _truth())
    )
    assert found.active == Bands().active


def test_bands_keep_their_defaults_without_holdout_values() -> None:
    assert tune_bands(_canonical(), rows_to_frame(RECORD_COLUMNS, [])) == Bands()


@cache
def _slice() -> Slice:
    return build_slice(
        big_registry(80),
        states=("TX", "OK", "AR"),
        neighbour_zips={"71101"},
        providers=40,
        records_per_provider=8,
    )


@cache
def _run() -> Run:
    return run_full(
        _slice(), registry=big_registry(80), client=None, as_of=date(2026, 12, 21)
    )


def test_every_record_is_in_a_bridge_or_in_exceptions() -> None:
    left = reconcile(_slice().records, _run())
    reasons = {r["reason"] for r in as_dicts(left)[1]}
    assert "unaccounted" not in reasons
    held = len(_run().canonical.bridge_record_provider)
    assert held + len(left) == len(_slice().records)


def test_report_carries_the_synthetic_data_note() -> None:
    found = report(_run(), _slice())
    assert found["data_note"] == "Measured on synthetic data"
    assert found["unaccounted"] == 0
    gates = json.dumps(found["gates"])
    for name in ("wrong_merge", "missed_match", "accuracy"):
        assert f'"{name}"' in gates
    json.dumps(found)


def test_the_learned_approach_is_compared_on_the_same_records() -> None:
    found = compare_approaches(_slice().records, big_registry(80), _slice().answer_key)
    assert set(found) == {"ensemble-vote", "ml-distant"}
    assert 0 <= found["ml-distant"]["matched"] <= 1


def test_the_report_command_writes_evaluation_json(tmp_path: Path) -> None:
    registry = tmp_path / "nppes.csv"
    big_registry(80).to_csv(registry, index=False)
    data, out = tmp_path / "data", tmp_path / "run1"
    made = [
        *("slice", "--registry", str(registry), "--out", str(data)),
        *("--providers", "30", "--records", "6"),
    ]
    assert cli.main(made) == 0
    assert cli.main(["run", "--data", str(data), "--out", str(out)]) == 0
    assert cli.main(["report", "--run", str(out), "--data", str(data)]) == 0
    written = json.loads((out / "evaluation.json").read_text("utf-8"))
    assert "comparison" in written


_OURS = {
    "location": 0.98,
    "phone": 0.98,
    "specialty": 0.96,
    "hours": 0.90,
    "accepting_new_patients": 0.92,
    "location_precision": 0.94,
}
_SIMPLE = {
    "location": 1.0,
    "phone": 1.0,
    "specialty": 0.88,
    "hours": 0.87,
    "accepting_new_patients": 0.86,
    "location_precision": 0.56,
}


def test_the_accuracy_gate_accepts_a_few_lost_sites_for_far_fewer_false_ones() -> None:
    assert accuracy_gate(_OURS, _SIMPLE)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("location", 0.94),
        ("phone", 0.94),
        ("location_precision", 0.55),
        ("hours", 0.86),
    ],
)
def test_the_accuracy_gate_fails_on_any_one_shortfall(name: str, value: float) -> None:
    assert not accuracy_gate(_OURS | {name: value}, _SIMPLE)


def test_records_given_another_providers_npi_are_counted() -> None:
    given = [("R1", "match", "1"), ("R2", "match", "9"), ("R3", "valid_npi", "9")]
    matches = [{"record_id": i, "outcome": o, "npi": n} for i, o, n in given]
    matches.append({"record_id": "R4", "outcome": "needs_review", "npi": ""})
    key = [_key(f"R{i}", "Pa", "missing") | {"true_npi": "1"} for i in range(1, 5)]

    found = wrong_npis(
        rows_to_frame(["record_id", "outcome", "npi"], matches),
        rows_to_frame(list(ANSWER_KEY_COLUMNS), key),
    )

    assert found == 1
    assert "wrong_npi" in report(_run(), _slice())
