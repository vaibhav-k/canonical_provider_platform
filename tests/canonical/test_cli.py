"""The command line: make a slice, run it, update it, apply decisions."""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any

import pytest

from canonical.registries import big_registry
from npifinder.canonical import cli
from npifinder.canonical.decisions import DECISION_COLUMNS
from npifinder.canonical.store import load_run
from npifinder.stress import as_dicts, rows_to_frame


class Fake:
    """A model that is never sure."""

    def choose(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        return {"choice": "1", "confidence": "medium", "reason": "close"}

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [[0.0] for _ in texts]


@cache
def _registry_text() -> str:
    return big_registry(80).to_csv(index=False)


def _make(tmp_path: Path) -> Path:
    registry = tmp_path / "nppes.csv"
    registry.write_text(_registry_text(), encoding="utf-8")
    data = tmp_path / "data"
    code = cli.main(
        [
            *("slice", "--registry", str(registry), "--out", str(data)),
            *("--providers", "30", "--records", "6", "--neighbour-zips", "71101"),
        ]
    )
    assert code == 0
    return data


def test_slice_writes_the_records_the_registry_and_a_delta(tmp_path: Path) -> None:
    data = _make(tmp_path)
    names = {path.name for path in data.iterdir()}
    assert {"records.csv", "verified.csv", "registry.csv", "delta.csv"} <= names
    assert len((data / "registry.csv").read_text("utf-8").splitlines()) == 81


def test_run_saves_tables_that_load_back(tmp_path: Path) -> None:
    data = _make(tmp_path)
    out = tmp_path / "run1"
    assert cli.main(["run", "--data", str(data), "--out", str(out)]) == 0
    run = load_run(out)
    assert run.summary["records"] == len(run.matches)
    assert len(run.canonical.provider) > 0
    saved = json.loads((out / "run.json").read_text("utf-8"))
    assert saved["as_of"] == run.as_of.isoformat()
    assert (out / "provider.csv").is_file()


def test_the_same_data_run_twice_gives_the_same_tables(tmp_path: Path) -> None:
    data = _make(tmp_path)
    first, second = tmp_path / "run1", tmp_path / "run2"
    assert cli.main(["run", "--data", str(data), "--out", str(first)]) == 0
    code = cli.main(
        ["run", "--data", str(data), "--out", str(second), "--previous", str(first)]
    )
    assert code == 0
    before, after = load_run(first), load_run(second)
    assert after.summary["affected_providers"] == 0
    assert as_dicts(after.canonical.provider) == as_dicts(before.canonical.provider)


def test_a_delta_updates_the_providers_it_touches(tmp_path: Path) -> None:
    data = _make(tmp_path)
    first, second = tmp_path / "run1", tmp_path / "run2"
    assert cli.main(["run", "--data", str(data), "--out", str(first)]) == 0
    code = cli.main(
        [
            *("run", "--data", str(data), "--out", str(second)),
            *("--previous", str(first), "--delta", str(data / "delta.csv")),
        ]
    )
    assert code == 0
    before, after = load_run(first), load_run(second)
    assert after.as_of > before.as_of
    assert after.summary["affected_providers"] > 0


def test_a_decision_file_is_applied_to_the_previous_run(tmp_path: Path) -> None:
    data = _make(tmp_path)
    first, second = tmp_path / "run1", tmp_path / "run2"
    assert cli.main(["run", "--data", str(data), "--out", str(first)]) == 0
    run = load_run(first)
    waiting = next(
        r for r in as_dicts(run.matches)[1] if r["outcome"] == "needs_review"
    )
    decision = dict.fromkeys(list(DECISION_COLUMNS), "") | {
        "item_id": waiting["record_id"],
        "kind": "match",
        "decision": "new_provider",
        "reviewer": "sam",
        "decided_at": "2026-12-22T10:00:00",
    }
    decisions = tmp_path / "decisions.csv"
    rows_to_frame(list(DECISION_COLUMNS), [decision]).to_csv(decisions, index=False)
    code = cli.main(
        [
            *("run", "--data", str(data), "--out", str(second)),
            *("--previous", str(first), "--decisions", str(decisions)),
        ]
    )
    assert code == 0
    placed = {r["record_id"]: r for r in as_dicts(load_run(second).matches)[1]}
    assert placed[waiting["record_id"]]["provider_id"]


def test_llm_runs_use_the_model_and_keep_its_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = _make(tmp_path)
    monkeypatch.setattr(cli, "_model", lambda: (Fake(), None))
    out = tmp_path / "run1"
    assert cli.main(["run", "--data", str(data), "--out", str(out), "--llm"]) == 0
    run = load_run(out)
    assert run.summary["llm_calls"] == len(run.answers)


def test_llm_without_settings_is_reported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data = _make(tmp_path)
    monkeypatch.chdir(tmp_path)
    for name in ("AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_CHAT_DEPLOYMENT"):
        monkeypatch.delenv(name, raising=False)
    code = cli.main(["run", "--data", str(data), "--out", str(tmp_path / "o"), "--llm"])
    assert code == 2
    assert "AZURE_OPENAI" in capsys.readouterr().err


def test_a_missing_data_folder_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = cli.main(
        ["run", "--data", str(tmp_path / "none"), "--out", str(tmp_path / "o")]
    )
    assert code == 2
    assert "none" in capsys.readouterr().err
