"""
Command-line tests: every flag runs end to end on tiny CSV files.

The data folder holds a handful of copies of one record, so the figures are trivial;
what is tested is that each option runs, prints what it promises and writes what it
should. Azure is replaced by ``StubClient``, so no network or credentials are needed.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from factories import VALID_NPI, StubClient, write_data_dir

from npifinder import cli
from npifinder.settings import AzureSettings

DEPLOYMENTS = (
    "AZURE_OPENAI_ENDPOINT=https://res.openai.azure.com\n"
    "AZURE_OPENAI_CHAT_DEPLOYMENT=chat-dep\n"
    "AZURE_OPENAI_EMBEDDING_DEPLOYMENT=embed-dep\n"
)


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """A data folder with twenty test records in each test file."""
    folder = tmp_path / "data"
    folder.mkdir()
    write_data_dir(folder, tests=20)
    return folder


@pytest.fixture
def env_file(tmp_path: Path) -> Path:
    """A ``.env`` that names the deployments."""
    path = tmp_path / "azure.env"
    path.write_text(DEPLOYMENTS, encoding="utf-8")
    return path


@pytest.fixture
def stub_azure(monkeypatch: pytest.MonkeyPatch) -> StubClient:
    """Replace the Azure client with a stub that answers from memory."""
    stub = StubClient()

    def make(_settings: AzureSettings) -> StubClient:
        """Ignore the settings and hand back the stub."""
        return stub

    monkeypatch.setattr(cli, "AzureClient", make)
    return stub


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    """Run the command and return what it printed."""
    cli.main(list(argv))
    return capsys.readouterr().out


def test_every_report_option_prints_its_section(
    data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--slice``, ``--sweep`` and ``--intervals`` each add their table."""
    out = run(
        capsys,
        "--data-dir",
        str(data_dir),
        "--approaches",
        "ensemble-plus",
        "--slice",
        "case_type",
        "--sweep",
        "--intervals",
    )
    assert "== ensemble-plus on hidden_npi" in out
    assert "standard" in out  # the sliced group
    assert "threshold  records" in out  # the sweep header
    assert "95% intervals (Wilson):" in out


def test_tune_chooses_on_one_half_and_reports_on_the_other(
    data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--tune`` says how many records it tuned on and how many it reports on."""
    out = run(
        capsys,
        "--data-dir",
        str(data_dir),
        "--approaches",
        "ensemble-plus",
        "--tune",
        "--max-wrong-rate",
        "0.1",
    )
    assert "tuned on" in out
    assert "reporting on the other" in out


@pytest.mark.parametrize("level", ["mild", "realistic", "harsh"])
def test_stress_levels_report_the_ceiling(
    data_dir: Path, capsys: pytest.CaptureFixture[str], level: str
) -> None:
    """A stress level prints the share of records that can still be solved."""
    out = run(
        capsys,
        "--data-dir",
        str(data_dir),
        "--approaches",
        "ensemble-plus",
        "--stress",
        level,
    )
    assert f"stress '{level}'" in out
    assert "ceiling for correct rate" in out


def test_predictions_are_saved_for_every_approach_and_test_file(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--output-dir`` writes one CSV per approach and test file."""
    out_dir = tmp_path / "out"
    run(
        capsys,
        "--data-dir",
        str(data_dir),
        "--approaches",
        "registry",
        "pool",
        "--output-dir",
        str(out_dir),
    )
    assert sorted(p.name for p in out_dir.iterdir()) == [
        "pool_hidden_npi.csv",
        "pool_no_npi.csv",
        "registry_hidden_npi.csv",
        "registry_no_npi.csv",
    ]


def test_check_azure_reports_both_deployments(
    env_file: Path, stub_azure: StubClient, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--check-azure`` makes one embeddings call and one chat call and says so."""
    out = run(capsys, "--check-azure", "--env-file", str(env_file))
    assert "embeddings deployment: OK" in out
    assert "chat deployment: OK" in out
    assert len(stub_azure.prompts) == 1


def test_the_llm_approach_runs_and_reports_its_request_count(
    data_dir: Path,
    env_file: Path,
    stub_azure: StubClient,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``ensemble-llm`` runs through the budgeted client and prints the usage line."""
    out = run(
        capsys,
        "--data-dir",
        str(data_dir),
        "--env-file",
        str(env_file),
        "--approaches",
        "ensemble-llm",
    )
    assert "== ensemble-llm on hidden_npi" in out
    assert "model requests used:" in out
    assert "of 2000" in out


def test_the_embedding_approach_runs(
    data_dir: Path,
    env_file: Path,
    stub_azure: StubClient,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``embedding`` needs only the embeddings deployment and still reports."""
    out = run(
        capsys,
        "--data-dir",
        str(data_dir),
        "--env-file",
        str(env_file),
        "--approaches",
        "embedding",
    )
    assert "== embedding on no_npi" in out


def test_recall_prints_a_table_per_test_file(
    data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--recall blocking`` needs no Azure and reports each test file."""
    out = run(capsys, "--data-dir", str(data_dir), "--recall", "blocking")
    assert "candidate recall on hidden_npi" in out
    assert "candidate recall on no_npi" in out
    assert "blocking (registry + pool)" in out


def test_recall_with_embeddings_adds_the_embedding_rows(
    data_dir: Path,
    env_file: Path,
    stub_azure: StubClient,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--recall embedding`` compares blocking, embedding and their interleaving."""
    out = run(
        capsys,
        "--data-dir",
        str(data_dir),
        "--env-file",
        str(env_file),
        "--recall",
        "embedding",
    )
    assert "blocking and embedding, alternating" in out
    assert "model requests used:" in out


def test_answers_are_the_true_npi_on_the_trivial_data(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """On twenty copies of an easy record every answer is the right NPI."""
    out_dir = tmp_path / "saved"
    run(
        capsys,
        "--data-dir",
        str(data_dir),
        "--approaches",
        "ensemble-plus",
        "--output-dir",
        str(out_dir),
    )
    saved = pd.read_csv(
        out_dir / "ensemble-plus_hidden_npi.csv", dtype=str, keep_default_na=False
    )
    assert set(saved["decided_npi"]) == {VALID_NPI}
