"""The audit trail: what is logged for every record, and how a run is compared."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from npifinder.audit import (
    Alert,
    RunInfo,
    audit_rows,
    compare_runs,
    fingerprint,
    new_run,
    summarise,
    write_run,
)

NOW = datetime(2026, 12, 17, 9, 30, tzinfo=timezone.utc)


def registry(first_zip: str = "75001") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "npi": ["1234567893", "1245319599"],
            "last_name": ["Patel", "Lee"],
            "first_name": ["Robert", "Ann"],
            "practice_address": ["1 Main St", "2 Oak Ave"],
            "zip": [first_zip, "60601"],
            "status": ["active", "deactivated"],
        }
    )


def decided() -> pd.DataFrame:
    """One record of each kind of outcome."""
    return pd.DataFrame(
        {
            "record_id": ["a", "b", "c", "d", "e"],
            "predicted_npi": [
                "1234567893",
                "1234567893",
                "1245319599",
                "",
                "1234567893",
            ],
            "score": [0.97, 0.7, 0.95, 0.0, 0.93],
            "margin": [0.4, 0.4, 0.4, 0.0, 0.01],
            "decided_npi": ["1234567893", "", "1245319599", "", ""],
            "npi_deactivated": [False, False, True, False, False],
        }
    )


def info() -> RunInfo:
    return new_run("ensemble-plus", 0.85, 0.03, registry(), now=NOW)


def test_the_fingerprint_changes_when_the_registry_changes() -> None:
    assert fingerprint(registry()) == fingerprint(registry())  # NOSONAR
    assert fingerprint(registry()) != fingerprint(registry("75002"))


def test_a_run_is_identified_by_time_and_registry() -> None:
    run = info()
    assert run.run_id.startswith("20261217-093000-")
    assert run.registry_rows == 2
    assert run.registry_sha256 == fingerprint(registry())
    assert run.threshold == 0.85


def test_every_record_gets_an_outcome_and_a_reason() -> None:
    rows = {r["record_id"]: r for r in audit_rows(decided(), info())}
    assert [(k, v["outcome"], v["reason"]) for k, v in sorted(rows.items())] == [
        ("a", "accepted", "accepted"),
        ("b", "review", "low_score"),
        ("c", "review", "deactivated_npi"),
        ("d", "review", "no_candidate"),
        ("e", "review", "low_margin"),
    ]
    assert rows["a"]["run_id"] == info().run_id
    assert rows["a"]["final_npi"] == "1234567893"
    assert rows["b"]["final_npi"] == ""


def test_the_summary_counts_outcomes_and_reasons() -> None:
    summary = summarise(audit_rows(decided(), info()))
    assert summary["records"] == 5
    assert summary["accepted"] == 1
    assert summary["accepted_share"] == 0.2
    assert summary["reasons"] == {
        "accepted": 1,
        "deactivated_npi": 1,
        "low_margin": 1,
        "low_score": 1,
        "no_candidate": 1,
    }
    assert summary["mean_score_accepted"] == 0.97


def test_an_empty_run_has_a_summary_of_zeros() -> None:
    summary = summarise([])
    assert summary["records"] == 0
    assert summary["accepted_share"] == 0.0
    assert summary["mean_score_accepted"] == 0.0


def test_nothing_is_flagged_when_two_runs_look_alike() -> None:
    summary = summarise(audit_rows(decided(), info()))
    assert compare_runs(summary, summary) == []


def test_a_shift_in_the_accepted_share_is_flagged() -> None:
    before = summarise(audit_rows(decided(), info()))
    after = {**before, "accepted_share": 0.6}
    alerts = compare_runs(after, before)
    assert [a.metric for a in alerts] == ["accepted_share"]
    assert "0.200 to 0.600" in alerts[0].message


def test_a_rise_in_records_with_no_candidate_is_flagged() -> None:
    before = summarise(audit_rows(decided(), info()))
    reasons = {"accepted": 1, "no_candidate": 3}
    after = {**before, "reasons": reasons}
    assert "no_candidate_share" in [a.metric for a in compare_runs(after, before)]


def test_a_small_wobble_is_not_flagged() -> None:
    before = summarise(audit_rows(decided(), info()))
    after = {**before, "accepted_share": 0.22}
    assert compare_runs(after, before, max_shift=0.05) == []


def test_alert_is_a_readable_line() -> None:
    assert str(Alert("m", "text")) == "m: text"


def test_a_run_is_written_as_manifest_audit_and_summary(tmp_path: Path) -> None:
    run = info()
    rows = audit_rows(decided(), run)
    folder = write_run(tmp_path, run, rows, summarise(rows))
    assert folder == tmp_path / run.run_id
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["approach"] == "ensemble-plus"
    assert manifest["registry_sha256"] == run.registry_sha256
    audit = pd.read_csv(folder / "audit.csv", dtype=str, keep_default_na=False)
    assert len(audit) == 5
    assert json.loads((folder / "summary.json").read_text())["records"] == 5


def test_a_repeated_run_id_gets_a_number() -> None:
    first = info()
    second = new_run(
        "ensemble-plus", 0.85, 0.03, registry(), now=NOW, taken={first.run_id}
    )
    third = new_run(
        "ensemble-plus",
        0.85,
        0.03,
        registry(),
        now=NOW,
        taken={first.run_id, second.run_id},
    )
    assert second.run_id == first.run_id + "-2"
    assert third.run_id == first.run_id + "-3"
