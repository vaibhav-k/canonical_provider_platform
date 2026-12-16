"""The command that makes a review queue and takes the reviewers' answers back."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from pathlib import Path

import pytest

from npifinder import reviewcli
from npifinder.pipeline import read_csv
from npifinder.synth import synthesize, write_dataset

SAMPLE = Path(__file__).parent / "fixtures" / "nppes_registry_sample.csv"


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("data")
    write_dataset(
        synthesize(read_csv(SAMPLE), seed=2, hidden=20, no_npi=40, pairs=40), folder
    )
    return folder


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    reviewcli.main(list(argv))
    return capsys.readouterr().out


def make_queue(
    capsys: pytest.CaptureFixture[str], data_dir: Path, runs: Path, *extra: str
) -> tuple[str, Path]:
    text = run(
        capsys,
        "queue",
        "--data-dir",
        str(data_dir),
        "--records",
        str(data_dir / "no_npi_test.csv"),
        "--runs",
        str(runs),
        *extra,
    )
    folder = sorted(p for p in runs.iterdir() if p.is_dir())[-1]
    return text, folder


def test_queue_writes_the_run_folder_and_the_review_queue(
    tmp_path: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    text, folder = make_queue(capsys, data_dir, tmp_path, "--spot-check", "3")
    assert "records" in text
    assert str(folder / "review_queue.csv") in text
    for name in ("manifest.json", "audit.csv", "summary.json", "review_queue.csv"):
        assert (folder / name).exists()
    queue = read_csv(folder / "review_queue.csv")
    assert (queue["kind"] == "spot_check").sum() == 3
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["records"] == 40


def test_a_second_run_is_compared_with_the_first(
    tmp_path: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    make_queue(capsys, data_dir, tmp_path)
    again = run(
        capsys,
        "queue",
        "--data-dir",
        str(data_dir),
        "--records",
        str(data_dir / "no_npi_test.csv"),
        "--runs",
        str(tmp_path),
        "--threshold",
        "0.999",
    )
    assert "accepted_share" in again


def fill(folder: Path, chooser: Callable[[dict[str, str]], str]) -> Path:
    """Write a copy of the queue with ``chooser(row)`` as each row's choice."""
    with (folder / "review_queue.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["chosen_npi"] = chooser(row)
        row["reviewer"] = "Dana" if row["chosen_npi"] else ""
    done = folder / "reviewed.csv"
    with done.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return done


def test_apply_writes_final_answers_labels_and_the_spot_check_estimate(
    tmp_path: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, folder = make_queue(capsys, data_dir, tmp_path, "--spot-check", "4")
    done = fill(
        folder, lambda r: r["proposed_npi"] if r["kind"] == "spot_check" else "NONE"
    )
    labels = tmp_path / "labels.csv"
    text = run(
        capsys,
        "apply",
        str(folder),
        str(done),
        "--data-dir",
        str(data_dir),
        "--labels",
        str(labels),
    )
    assert "spot check: 0 wrong of 4" in text
    final = read_csv(folder / "final.csv")
    assert len(final) == 40
    assert (final["source"] == "pending").sum() == 0
    assert len(read_csv(labels)) > 0


def test_apply_with_nothing_reviewed_leaves_the_queue_pending(
    tmp_path: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, folder = make_queue(capsys, data_dir, tmp_path, "--spot-check", "2")
    text = run(
        capsys,
        "apply",
        str(folder),
        str(folder / "review_queue.csv"),
        "--data-dir",
        str(data_dir),
    )
    assert "pending" in text
    assert not (folder / "labels.csv").exists()


def test_apply_reports_bad_entries_in_one_line_each(
    tmp_path: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, folder = make_queue(capsys, data_dir, tmp_path, "--spot-check", "2")
    done = fill(folder, lambda r: "123")
    with pytest.raises(SystemExit, match="not a valid NPI"):
        run(capsys, "apply", str(folder), str(done), "--data-dir", str(data_dir))
