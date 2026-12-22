"""Tests for the streamed generator that writes volumes too large to hold in memory."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd
import pytest
from factories import make_registry

from npifinder import datacli
from npifinder.pipeline import load_data_dir, read_csv
from npifinder.schema import ANSWER_KEY_COLUMNS, SOURCE_COLUMNS
from npifinder.stress import as_dicts
from npifinder.synth import (
    NoiseLevels,
    SynthError,
    synthesize_stream,
    volume_noise,
)


@pytest.fixture(scope="module")
def registry() -> pd.DataFrame:
    return make_registry(120)


def ids(path: Path) -> list[str]:
    with path.open(encoding="utf-8", newline="") as handle:
        return [row["record_id"] for row in csv.DictReader(handle)]


def test_volume_noise_gives_the_requested_mean_and_enough_systems() -> None:
    noise = volume_noise(30)
    mean = sum(
        c * w for c, w in zip(noise.record_counts, noise.record_weights, strict=True)
    )
    assert mean == pytest.approx(30, abs=1)
    assert noise.systems > max(noise.record_counts)


def test_volume_noise_of_one_record_still_works() -> None:
    noise = volume_noise(1)
    assert min(noise.record_counts) == 1


def test_the_stream_writes_the_seven_files_with_every_record_once(
    tmp_path: Path, registry: pd.DataFrame
) -> None:
    noise = NoiseLevels(record_counts=(5,), record_weights=(1.0,))
    summary = synthesize_stream(
        registry, tmp_path, seed=1, noise=noise, chunk_records=100, hidden=10, no_npi=10
    )
    pool = ids(tmp_path / "source_records.csv")
    tests = ids(tmp_path / "hidden_npi_test.csv") + ids(tmp_path / "no_npi_test.csv")
    everything = pool + tests
    assert len(everything) == summary.records == len(set(everything))
    assert summary.records == 5 * summary.providers
    assert summary.chunks > 1
    assert ids(tmp_path / "pool_truth.csv") == pool
    for name in ("npi_registry", "answer_key", "labelled_pairs"):
        assert (tmp_path / f"{name}.csv").exists()


def test_every_provider_gets_the_requested_number_of_records(
    tmp_path: Path, registry: pd.DataFrame
) -> None:
    noise = NoiseLevels(record_counts=(4,), record_weights=(1.0,))
    summary = synthesize_stream(
        registry, tmp_path, seed=2, noise=noise, coverage=1.0, chunk_records=80
    )
    assert summary.providers == len(registry)
    assert summary.records == 4 * len(registry)


def test_the_stream_is_the_same_for_the_same_seed(
    tmp_path: Path, registry: pd.DataFrame
) -> None:
    noise = NoiseLevels(record_counts=(3,), record_weights=(1.0,))
    for name in ("one", "two"):
        synthesize_stream(registry, tmp_path / name, seed=3, noise=noise)
    for file in ("source_records.csv", "hidden_npi_test.csv", "answer_key.csv"):
        one = (tmp_path / "one" / file).read_bytes()
        assert one == (tmp_path / "two" / file).read_bytes()


def test_the_held_out_records_have_a_blank_npi_and_an_answer_and_a_twin(
    tmp_path: Path, registry: pd.DataFrame
) -> None:
    noise = NoiseLevels(record_counts=(6,), record_weights=(1.0,))
    synthesize_stream(
        registry, tmp_path, seed=4, noise=noise, chunk_records=200, hidden=8, no_npi=5
    )
    data = load_data_dir(tmp_path)
    hidden = read_csv(tmp_path / "hidden_npi_test.csv")
    assert (hidden["npi"] == "").all()
    assert set(hidden["record_id"]) <= set(data["answer_key"]["record_id"])
    assert list(data["answer_key"].columns) == ANSWER_KEY_COLUMNS
    assert list(hidden.columns) == SOURCE_COLUMNS
    _, truth = as_dicts(read_csv(tmp_path / "pool_truth.csv"))
    twins = {r["true_npi"] for r in truth if r["npi_status"] == "valid"}
    _, key = as_dicts(data["answer_key"])
    assert {r["true_npi"] for r in key if r["npi_status"] == "valid"} <= twins


def test_a_record_count_larger_than_the_number_of_systems_is_refused(
    tmp_path: Path, registry: pd.DataFrame
) -> None:
    noise = NoiseLevels(systems=3, record_counts=(5,), record_weights=(1.0,))
    with pytest.raises(SynthError, match="systems"):
        synthesize_stream(registry, tmp_path, noise=noise)


def test_a_chunk_size_below_one_is_refused(
    tmp_path: Path, registry: pd.DataFrame
) -> None:
    with pytest.raises(SynthError, match="chunk_records"):
        synthesize_stream(registry, tmp_path, chunk_records=0)


def test_scale_command_writes_a_volume_and_reports_it(
    tmp_path: Path, registry: pd.DataFrame, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "registry.csv"
    registry.to_csv(source, index=False)
    out = tmp_path / "big"
    args = ["scale", str(source), str(out), "--records-per-provider", "6"]
    datacli.main([*args, "--chunk-records", "150", "--hidden", "5", "--no-npi", "5"])
    text = capsys.readouterr().out
    assert "records" in text
    summary = json.loads((out / "scale_summary.json").read_text(encoding="utf-8"))
    assert summary["records"] > 0
    assert summary["chunks"] >= 1
